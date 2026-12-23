# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Model-scoped tuned-table overlays in ``aiter.jit.core``.

Loads ``aiter/jit/core.py`` standalone (no built aiter package, no GPU) and
drives config resolution against a synthetic ``aiter/configs`` tree.
"""

import csv
import importlib.machinery
import importlib.util
import os
import shutil
import sys
import tempfile
import types
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_CORE = _REPO / "aiter" / "jit" / "core.py"
_UTILS = _REPO / "aiter" / "jit" / "utils"

_HEADER = (
    "gfx,cu_num,M,N,K,bias,dtype,outdtype,scaleAB,"
    "bpreshuffle,libtype,solidx,splitK,us,kernelName"
)


def _write(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [_HEADER] + [
        f"gfx950,256,{m},64,4096,False,torch.bfloat16,"
        f"torch.bfloat16,False,False,flydsl,0,1,10.0,{k}"
        for m, k in rows
    ]
    path.write_text("\n".join(lines) + "\n")


def _by_m(path):
    with open(path, newline="") as fh:
        return {int(row["M"]): row["kernelName"] for row in csv.DictReader(fh)}


def _resolve(core, name="bf16_tuned_gemm"):
    default = f"{core.AITER_ROOT_DIR}/aiter/configs/{name}.csv"
    return core.AITER_CONFIGS.get_config_file("AITER_CONFIG_GEMM_BF16", default, name)


@pytest.fixture
def core(tmp_path, monkeypatch):
    """Load a private copy of core.py from a synthetic aiter tree."""
    for env_name in ("AITER_CONFIG_GEMM_BF16", "AITER_SELECT"):
        monkeypatch.delenv(env_name, raising=False)
    root = tmp_path / "root"
    cfg = root / "aiter" / "configs"
    mc = cfg / "model_configs"
    models = mc / "models"
    cfg.mkdir(parents=True)
    (cfg / "bf16_untuned_gemm.csv").write_text(
        "M,N,K,bias,dtype,outdtype,scaleAB,bpreshuffle\n"
    )
    _write(cfg / "bf16_tuned_gemm.csv", [(16, "base16"), (48, "base48")])
    _write(mc / "flat_bf16_tuned_gemm.csv", [(64, "flat64")])
    _write(
        models / "demo" / "a_bf16_tuned_gemm.csv", [(48, "model48"), (80, "model80")]
    )
    _write(models / "demo" / "b_bf16_tuned_gemm.csv", [(96, "extra96")])
    _write(models / "demo" / "untuned_ignored_bf16_tuned_gemm.csv", [(200, "ignored")])
    _write(models / "other" / "other_bf16_tuned_gemm.csv", [(48, "other48")])

    jit_dir = root / "aiter" / "jit"
    jit_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(_CORE, jit_dir / "core.py")
    shutil.copytree(_UTILS, jit_dir / "utils")

    for name, path in (("aiter", root / "aiter"), ("aiter.jit", jit_dir)):
        spec = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
        spec.submodule_search_locations = [str(path)]
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        module.__spec__ = spec
        monkeypatch.setitem(sys.modules, name, module)
    original_path = list(sys.path)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    try:
        spec = importlib.util.spec_from_file_location(
            "aiter.jit.core", jit_dir / "core.py"
        )
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, "aiter.jit.core", module)
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = original_path
    yield module


def test_default_model_key_reset_and_cache_clearer(core):
    assert core.AITER_CONFIGS.model_key is None
    base = _resolve(core)
    assert Path(base).name == "bf16_tuned_gemm.csv"
    assert _by_m(base) == {16: "base16", 48: "base48", 64: "flat64"}
    calls = []
    core.AITER_CONFIGS.register_cache_clearer(
        "unit.callback", lambda: calls.append("called")
    )
    core.AITER_CONFIGS.register_cache_clearer(
        "unit.callback", lambda: calls.append("called")
    )
    core.AITER_CONFIGS.set_model_key("demo")
    assert calls == ["called"]
    assert Path(_resolve(core)).parent.name == "demo"
    cleared = core.AITER_CONFIGS.set_model_key(None)
    assert isinstance(cleared, list) and cleared
    assert cleared.count("unit.callback") == 1
    assert any("get_config_file" in name for name in cleared)
    assert calls == ["called", "called"]
    assert core.AITER_CONFIGS.model_key is None
    path = _resolve(core)
    assert Path(path) == Path(base)
    assert _by_m(path) == {16: "base16", 48: "base48", 64: "flat64"}


@pytest.mark.parametrize(
    "bad", ["", "   ", ".", "..", "../demo", "a/b", "demo name", 123]
)
def test_set_model_key_rejects_invalid_keys(core, bad):
    with pytest.raises(ValueError):
        core.AITER_CONFIGS.set_model_key(bad)
    assert core.AITER_CONFIGS.model_key is None


def test_overlay_overrides_same_key_and_keeps_base_rows(core):
    core.AITER_CONFIGS.set_model_key("demo")
    assert core.AITER_CONFIGS.model_key == "demo"
    path = _resolve(core)
    p = Path(path)
    assert p.parent == Path(tempfile.gettempdir(), "aiter_configs/models/demo")
    assert p.name.startswith("bf16_tuned_gemm_") and p.suffix == ".csv"
    assert _by_m(path) == {
        16: "base16",
        48: "model48",
        64: "flat64",
        80: "model80",
        96: "extra96",
    }

    # Switching A -> B -> A -> None must refresh without any manual cache_clear.
    core.AITER_CONFIGS.set_model_key("other")
    other = _resolve(core)
    assert Path(other).parent.name == "other"
    assert _by_m(other) == {16: "base16", 48: "other48", 64: "flat64"}

    core.AITER_CONFIGS.set_model_key("demo")
    assert _by_m(_resolve(core))[48] == "model48"

    core.AITER_CONFIGS.set_model_key(None)
    assert _by_m(_resolve(core)) == {16: "base16", 48: "base48", 64: "flat64"}

    dup = Path(core.AITER_ROOT_DIR) / (
        "aiter/configs/model_configs/models/demo/dup_bf16_tuned_gemm.csv"
    )
    _write(dup, [(120, "dup1"), (120, "dup2")])
    core.AITER_CONFIGS.set_model_key("demo")
    with pytest.raises(RuntimeError, match="duplicate shape"):
        _resolve(core)


def test_overlay_output_path_isolated_by_content_digest(core):
    core.AITER_CONFIGS.set_model_key("demo")
    path_v1 = Path(_resolve(core))
    rows_v1 = _by_m(path_v1)

    extra = Path(core.AITER_ROOT_DIR) / (
        "aiter/configs/model_configs/models/demo/c_bf16_tuned_gemm.csv"
    )
    _write(extra, [(112, "extra112")])
    core.AITER_CONFIGS.set_model_key("demo")
    path_v2 = Path(_resolve(core))

    assert path_v2 != path_v1
    assert _by_m(path_v1) == rows_v1
    assert _by_m(path_v2)[112] == "extra112"


def test_zero_byte_overlay_falls_back_to_base(core):
    empty_dir = Path(core.AITER_ROOT_DIR) / "aiter/configs/model_configs/models/empty"
    empty_dir.mkdir(parents=True, exist_ok=True)
    (empty_dir / "zero_bf16_tuned_gemm.csv").write_text("")

    base = _resolve(core)
    core.AITER_CONFIGS.set_model_key("empty")
    resolved = _resolve(core)
    assert Path(resolved) == Path(base)
    assert _by_m(resolved) == {16: "base16", 48: "base48", 64: "flat64"}


def test_set_model_key_runs_all_clearers_even_if_one_raises(core):
    ran = []

    def boom():
        ran.append("boom")
        raise RuntimeError("clearer failure")

    core.AITER_CONFIGS.register_cache_clearer("unit.boom", boom)
    core.AITER_CONFIGS.register_cache_clearer("unit.after", lambda: ran.append("after"))
    with pytest.raises(RuntimeError, match="clearer failure"):
        core.AITER_CONFIGS.set_model_key("demo")
    assert ran == ["boom", "after"]


def test_explicit_env_override_wins_over_model_key(core, tmp_path, monkeypatch):
    env_file = tmp_path / "env_bf16.csv"
    second_file = tmp_path / "env2_bf16.csv"
    _write(env_file, [(72, "env72")])
    _write(second_file, [(88, "env88")])
    core.AITER_CONFIGS.set_model_key("demo")

    monkeypatch.setenv("AITER_CONFIG_GEMM_BF16", str(env_file))
    core.AITER_CONFIG.get_config_file.cache_clear()
    resolved = _resolve(core)
    assert resolved == str(env_file)
    assert _by_m(resolved) == {72: "env72"}

    monkeypatch.setenv("AITER_CONFIG_GEMM_BF16", f"{env_file}{os.pathsep}{second_file}")
    core.AITER_CONFIG.get_config_file.cache_clear()
    merged = _resolve(core)
    assert Path(merged).name == "bf16_tuned_gemm.csv"
    assert _by_m(merged) == {72: "env72", 88: "env88"}

    monkeypatch.delenv("AITER_CONFIG_GEMM_BF16")
    core.AITER_CONFIG.get_config_file.cache_clear()
    scoped = _resolve(core)
    assert Path(scoped).parent.name == "demo"
    assert _by_m(scoped)[80] == "model80"
