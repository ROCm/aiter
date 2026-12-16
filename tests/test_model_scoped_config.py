# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Model-scoped tuned-table resolution in ``aiter.jit.core``.

Loads ``aiter/jit/core.py`` on its own (no built aiter package, no GPU) and
drives the real config resolution against a synthetic ``aiter/configs`` tree.
"""

from __future__ import annotations

import ast
import csv
import functools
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

_BF16_COLS = [
    "gfx",
    "cu_num",
    "M",
    "N",
    "K",
    "bias",
    "dtype",
    "outdtype",
    "scaleAB",
    "bpreshuffle",
    "libtype",
    "solidx",
    "splitK",
    "us",
    "kernelName",
]
_BF16_UNTUNED_COLS = [
    "M",
    "N",
    "K",
    "bias",
    "dtype",
    "outdtype",
    "scaleAB",
    "bpreshuffle",
]
_FMOE_COLS = [
    "cu_num",
    "token",
    "model_dim",
    "inter_dim",
    "expert",
    "topk",
    "act_type",
    "dtype",
    "q_dtype_a",
    "q_dtype_w",
    "q_type",
    "use_g1u1",
    "doweight_stage1",
    "us",
    "kernelName1",
    "kernelName2",
]
_FMOE_UNTUNED_COLS = [
    "token",
    "model_dim",
    "inter_dim",
    "expert",
    "topk",
    "act_type",
    "dtype",
    "q_dtype_a",
    "q_dtype_w",
    "q_type",
    "use_g1u1",
    "doweight_stage1",
]


def _bf16_row(m: int, kernel: str, us: str = "10.0") -> dict:
    return {
        "gfx": "gfx950",
        "cu_num": "256",
        "M": str(m),
        "N": "64",
        "K": "4096",
        "bias": "False",
        "dtype": "torch.bfloat16",
        "outdtype": "torch.bfloat16",
        "scaleAB": "False",
        "bpreshuffle": "False",
        "libtype": "flydsl",
        "solidx": "0",
        "splitK": "1",
        "us": us,
        "kernelName": kernel,
    }


def _fmoe_row(token: int, kernel1: str, us: str = "10.0") -> dict:
    return {
        "cu_num": "256",
        "token": str(token),
        "model_dim": "4096",
        "inter_dim": "4096",
        "expert": "64",
        "topk": "1",
        "act_type": "ActivationType.Silu",
        "dtype": "torch.bfloat16",
        "q_dtype_a": "torch.bfloat16",
        "q_dtype_w": "torch.float4_e2m1fn_x2",
        "q_type": "QuantType.per_1x32",
        "use_g1u1": "1",
        "doweight_stage1": "1",
        "us": us,
        "kernelName1": kernel1,
        "kernelName2": f"{kernel1}_2",
    }


def _write_csv(path: Path, cols: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def _read_rows(path: str | Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _kernels(path: str | Path) -> list[str]:
    return [row["kernelName"] for row in _read_rows(path)]


def _resolve(core: types.ModuleType, env_name: str, name: str) -> str:
    type(core.AITER_CONFIGS).get_config_file.cache_clear()
    default_file = str(Path(core.AITER_ROOT_DIR) / "aiter" / "configs" / f"{name}.csv")
    return core.AITER_CONFIGS.get_config_file(env_name, default_file, name)


@pytest.fixture
def scope_root(tmp_path):
    """Synthetic aiter tree with flat, common/, and per-model tables."""
    root = tmp_path / "root"
    cfg = root / "aiter" / "configs"
    mc = cfg / "model_configs"
    _write_csv(cfg / "bf16_untuned_gemm.csv", _BF16_UNTUNED_COLS, [])
    _write_csv(cfg / "bf16_tuned_gemm.csv", _BF16_COLS, [_bf16_row(16, "canon")])
    _write_csv(cfg / "untuned_fmoe.csv", _FMOE_UNTUNED_COLS, [])
    _write_csv(cfg / "tuned_fmoe.csv", _FMOE_COLS, [_fmoe_row(8, "canon_moe")])
    _write_csv(
        mc / "flat_stock_bf16_tuned_gemm.csv",
        _BF16_COLS,
        [_bf16_row(32, "flat")],
    )
    _write_csv(
        mc / "untuned_ignored_bf16_tuned_gemm.csv",
        _BF16_COLS,
        [_bf16_row(33, "untuned")],
    )
    _write_csv(
        mc / "common" / "common_bf16_tuned_gemm.csv",
        _BF16_COLS,
        [_bf16_row(40, "common")],
    )
    _write_csv(
        mc / "models" / "muse_spark_open" / "family_bf16_tuned_gemm.csv",
        _BF16_COLS,
        [_bf16_row(48, "family")],
    )
    _write_csv(
        mc / "models" / "other_family" / "other_bf16_tuned_gemm.csv",
        _BF16_COLS,
        [_bf16_row(56, "other")],
    )
    _write_csv(
        mc / "flat_fp4_tuned_fmoe.csv",
        _FMOE_COLS,
        [_fmoe_row(16, "flat_moe")],
    )
    _write_csv(
        mc / "models" / "muse_spark_open" / "muse_spark_fp4_ep4_tuned_fmoe.csv",
        _FMOE_COLS,
        [_fmoe_row(32, "family_moe")],
    )
    return root


@pytest.fixture
def core(tmp_path, scope_root, monkeypatch):
    """Load a private copy of core.py from the synthetic root."""
    for name in ("AITER_CONFIG_GEMM_BF16", "AITER_CONFIG_FMOE", "AITER_SELECT"):
        monkeypatch.delenv(name, raising=False)
    jit_dir = scope_root / "aiter" / "jit"
    jit_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(_CORE, jit_dir / "core.py")
    try:
        os.symlink(_UTILS, jit_dir / "utils")
    except OSError:
        shutil.copytree(_UTILS, jit_dir / "utils")

    def _package(name: str, path: Path) -> types.ModuleType:
        spec = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
        spec.submodule_search_locations = [str(path)]
        spec.origin = str(path / "__init__.py")
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        module.__file__ = spec.origin
        module.__spec__ = spec
        return module

    monkeypatch.setitem(sys.modules, "aiter", _package("aiter", scope_root / "aiter"))
    monkeypatch.setitem(sys.modules, "aiter.jit", _package("aiter.jit", jit_dir))
    original_path = list(sys.path)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    try:
        spec = importlib.util.spec_from_file_location(
            "aiter_model_scope_core_test", jit_dir / "core.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = original_path
    yield module


def test_model_config_files_legacy_and_scoped(core, scope_root):
    mc = scope_root / "aiter" / "configs" / "model_configs"

    legacy = core.model_config_files("bf16_tuned_gemm")
    assert [Path(p).name for p in legacy] == ["flat_stock_bf16_tuned_gemm.csv"]

    scoped = core.model_config_files("bf16_tuned_gemm", model_key="muse_spark_open")
    assert [Path(p).name for p in scoped] == [
        "common_bf16_tuned_gemm.csv",
        "family_bf16_tuned_gemm.csv",
    ]

    other = core.model_config_files("bf16_tuned_gemm", model_key="other_family")
    assert [Path(p).name for p in other] == [
        "common_bf16_tuned_gemm.csv",
        "other_bf16_tuned_gemm.csv",
    ]

    # Without common/ the family directory alone still resolves.
    shutil.rmtree(mc / "common")
    scoped2 = core.model_config_files("bf16_tuned_gemm", model_key="muse_spark_open")
    assert [Path(p).name for p in scoped2] == ["family_bf16_tuned_gemm.csv"]

    for bad in ("", "...", " / "):
        with pytest.raises(ValueError):
            core.model_config_files("bf16_tuned_gemm", model_key=bad)
    with pytest.raises(ValueError, match="no model-scoped config directory"):
        core.model_config_files("bf16_tuned_gemm", model_key="missing_family")


def test_scoped_resolution_and_legacy_reset(core):
    legacy_path = _resolve(core, "AITER_CONFIG_GEMM_BF16", "bf16_tuned_gemm")
    assert Path(legacy_path).name == "bf16_tuned_gemm.csv"
    assert _kernels(legacy_path) == ["canon", "flat"]

    cleared = core.AITER_CONFIGS.set_model_key("muse_spark_open")
    assert isinstance(cleared, list)
    assert core.AITER_CONFIGS.model_key == "muse_spark_open"
    scoped_path = _resolve(core, "AITER_CONFIG_GEMM_BF16", "bf16_tuned_gemm")
    assert Path(scoped_path).name == "bf16_tuned_gemm__muse_spark_open.csv"
    assert Path(scoped_path).parent.name == "aiter_configs"
    assert _kernels(scoped_path) == ["canon", "common", "family"]

    # Repeating the same key invalidates the cache and keeps the scoped table.
    core.AITER_CONFIGS.set_model_key("muse_spark_open")
    assert _resolve(core, "AITER_CONFIG_GEMM_BF16", "bf16_tuned_gemm") == scoped_path

    # An invalid token raises without dropping the active scope.
    with pytest.raises(ValueError):
        core.AITER_CONFIGS.set_model_key("...")
    assert core.AITER_CONFIGS.model_key == "muse_spark_open"

    cleared = core.AITER_CONFIGS.set_model_key(None)
    assert isinstance(cleared, list)
    assert core.AITER_CONFIGS.model_key is None
    legacy_path2 = _resolve(core, "AITER_CONFIG_GEMM_BF16", "bf16_tuned_gemm")
    assert legacy_path2 == legacy_path
    assert _kernels(legacy_path2) == ["canon", "flat"]


def test_scoped_key_applies_to_every_tuned_family(core):
    legacy = _resolve(core, "AITER_CONFIG_FMOE", "tuned_fmoe")
    assert Path(legacy).name == "tuned_fmoe.csv"
    assert [row["kernelName1"] for row in _read_rows(legacy)] == [
        "canon_moe",
        "flat_moe",
    ]

    core.AITER_CONFIGS.set_model_key("muse_spark_open")
    scoped = _resolve(core, "AITER_CONFIG_FMOE", "tuned_fmoe")
    assert Path(scoped).name == "tuned_fmoe__muse_spark_open.csv"
    assert [row["kernelName1"] for row in _read_rows(scoped)] == [
        "canon_moe",
        "family_moe",
    ]

    core.AITER_CONFIGS.set_model_key(None)
    backward = _resolve(core, "AITER_CONFIG_FMOE", "tuned_fmoe")
    assert Path(backward).name == "tuned_fmoe.csv"
    assert [row["kernelName1"] for row in _read_rows(backward)] == [
        "canon_moe",
        "flat_moe",
    ]


def test_unknown_model_key_fails_loudly(core):
    core.AITER_CONFIGS.set_model_key("missing_family")
    assert core.AITER_CONFIGS.model_key == "missing_family"
    with pytest.raises(ValueError, match="no model-scoped config directory"):
        _resolve(core, "AITER_CONFIG_GEMM_BF16", "bf16_tuned_gemm")


def test_set_model_key_invalidates_tuned_caches(core, monkeypatch):
    def _bf16_path():
        return core.AITER_CONFIGS.AITER_CONFIG_GEMM_BF16_FILE

    tg = types.ModuleType("aiter.tuned_gemm")

    @functools.lru_cache(maxsize=1)
    def get_GEMM_A16W16_config_():
        return {"path": _bf16_path()}

    @functools.lru_cache(maxsize=4096)
    def get_GEMM_A16W16_config(M, N, K):
        return get_GEMM_A16W16_config_()["path"]

    class _TunedGemm:
        def __init__(self):
            self.tune_path = _bf16_path()

    tg.get_GEMM_A16W16_config_ = get_GEMM_A16W16_config_
    tg.get_GEMM_A16W16_config = get_GEMM_A16W16_config
    tg.tune_path = _bf16_path()
    tg.tgemm = _TunedGemm()
    monkeypatch.setitem(sys.modules, "aiter.tuned_gemm", tg)

    opus = types.ModuleType("aiter.ops.opus.policy")

    @functools.lru_cache(maxsize=64)
    def _load_a16w16_opus_tuned():
        return _bf16_path()

    @functools.lru_cache(maxsize=4096)
    def lookup_a16w16_opus_config(arch, cu_num, M, N, K):
        return _load_a16w16_opus_tuned()

    opus._load_a16w16_opus_tuned = _load_a16w16_opus_tuned
    opus.lookup_a16w16_opus_config = lookup_a16w16_opus_config
    monkeypatch.setitem(sys.modules, "aiter.ops.opus.policy", opus)

    cleared_calls = []

    def _clear_custom_cache():
        cleared_calls.append("custom")

    assert (
        core.register_model_scope_cache_clearer(_clear_custom_cache)
        is _clear_custom_cache
    )
    core.register_model_scope_cache_clearer(_clear_custom_cache)

    legacy = _resolve(core, "AITER_CONFIG_GEMM_BF16", "bf16_tuned_gemm")
    assert Path(legacy).name == "bf16_tuned_gemm.csv"
    assert tg.get_GEMM_A16W16_config_()["path"] == legacy
    assert tg.get_GEMM_A16W16_config(64, 64, 4096) == legacy
    assert Path(tg.tune_path).name == "bf16_tuned_gemm.csv"
    assert Path(tg.tgemm.tune_path).name == "bf16_tuned_gemm.csv"
    assert Path(opus._load_a16w16_opus_tuned()).name == "bf16_tuned_gemm.csv"
    assert (
        Path(opus.lookup_a16w16_opus_config("gfx950", 256, 64, 64, 4096)).name
        == "bf16_tuned_gemm.csv"
    )
    assert tg.get_GEMM_A16W16_config_.cache_info().currsize == 1
    assert tg.get_GEMM_A16W16_config.cache_info().currsize == 1
    assert opus._load_a16w16_opus_tuned.cache_info().currsize == 1
    assert opus.lookup_a16w16_opus_config.cache_info().currsize == 1

    cleared = core.AITER_CONFIGS.set_model_key("muse_spark_open")
    assert "aiter.tuned_gemm.get_GEMM_A16W16_config_" in cleared
    assert "aiter.tuned_gemm.get_GEMM_A16W16_config" in cleared
    assert "aiter.tuned_gemm.tune_path" in cleared
    assert "aiter.tuned_gemm.tgemm.tune_path" in cleared
    assert "aiter.ops.opus.policy._load_a16w16_opus_tuned" in cleared
    assert "aiter.ops.opus.policy.lookup_a16w16_opus_config" in cleared
    assert cleared_calls == ["custom"]

    assert tg.get_GEMM_A16W16_config_.cache_info().currsize == 0
    assert tg.get_GEMM_A16W16_config.cache_info().currsize == 0
    assert opus._load_a16w16_opus_tuned.cache_info().currsize == 0
    assert opus.lookup_a16w16_opus_config.cache_info().currsize == 0

    scoped = _resolve(core, "AITER_CONFIG_GEMM_BF16", "bf16_tuned_gemm")
    assert Path(scoped).name == "bf16_tuned_gemm__muse_spark_open.csv"
    assert Path(tg.tune_path).name == "bf16_tuned_gemm__muse_spark_open.csv"
    assert Path(tg.tgemm.tune_path).name == "bf16_tuned_gemm__muse_spark_open.csv"
    assert tg.get_GEMM_A16W16_config_()["path"] == scoped
    assert tg.get_GEMM_A16W16_config(64, 64, 4096) == scoped
    assert opus._load_a16w16_opus_tuned() == scoped

    cleared_reset = core.AITER_CONFIGS.set_model_key(None)
    assert isinstance(cleared_reset, list) and cleared_reset
    assert Path(tg.tune_path).name == "bf16_tuned_gemm.csv"
    assert Path(tg.tgemm.tune_path).name == "bf16_tuned_gemm.csv"
    assert Path(opus._load_a16w16_opus_tuned()).name == "bf16_tuned_gemm.csv"


def test_env_tables_override_scoped_scan(core, tmp_path, monkeypatch):
    core.AITER_CONFIGS.set_model_key("muse_spark_open")
    single = tmp_path / "single_bf16.csv"
    _write_csv(single, _BF16_COLS, [_bf16_row(72, "env_single")])
    monkeypatch.setenv("AITER_CONFIG_GEMM_BF16", str(single))
    resolved = _resolve(core, "AITER_CONFIG_GEMM_BF16", "bf16_tuned_gemm")
    assert resolved == str(single)
    assert _kernels(resolved) == ["env_single"]

    first = tmp_path / "first_bf16.csv"
    second = tmp_path / "second_bf16.csv"
    _write_csv(first, _BF16_COLS, [_bf16_row(80, "env_first")])
    _write_csv(second, _BF16_COLS, [_bf16_row(88, "env_second")])
    monkeypatch.setenv("AITER_CONFIG_GEMM_BF16", f"{first}{os.pathsep}{second}")
    merged = _resolve(core, "AITER_CONFIG_GEMM_BF16", "bf16_tuned_gemm")
    assert Path(merged).name == "bf16_tuned_gemm__muse_spark_open.csv"
    assert _kernels(merged) == ["env_first", "env_second"]

    # In legacy mode the same multi-path env keeps the historical merge name.
    core.AITER_CONFIGS.set_model_key(None)
    merged_legacy = _resolve(core, "AITER_CONFIG_GEMM_BF16", "bf16_tuned_gemm")
    assert Path(merged_legacy).name == "bf16_tuned_gemm.csv"
    assert _kernels(merged_legacy) == ["env_first", "env_second"]


def test_duplicate_shapes_still_rejected_in_scoped_merge(core, scope_root):
    family = (
        scope_root
        / "aiter"
        / "configs"
        / "model_configs"
        / "models"
        / "muse_spark_open"
        / "family_bf16_tuned_gemm.csv"
    )
    _write_csv(family, _BF16_COLS, [_bf16_row(16, "family_dup")])
    core.AITER_CONFIGS.set_model_key("muse_spark_open")
    with pytest.raises(RuntimeError, match="duplicate shape"):
        _resolve(core, "AITER_CONFIG_GEMM_BF16", "bf16_tuned_gemm")


def test_legacy_subclass_without_output_name_parameter(core, tmp_path, monkeypatch):
    """An AITER_CONFIG subclass overriding the legacy update_config_files
    signature (no output_name) still resolves flat and env tables."""

    class _LegacyConfig(core.AITER_CONFIG):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def update_config_files(self, file_path, merge_name, env_name=None):
            self.calls += 1
            return super().update_config_files(file_path, merge_name, env_name)

    config = _LegacyConfig()
    default_file = str(
        Path(core.AITER_ROOT_DIR) / "aiter" / "configs" / "bf16_tuned_gemm.csv"
    )

    def resolve():
        core.AITER_CONFIG.get_config_file.cache_clear()
        return config.get_config_file(
            "AITER_CONFIG_GEMM_BF16", default_file, "bf16_tuned_gemm"
        )

    flat = resolve()
    assert Path(flat).name == "bf16_tuned_gemm.csv"
    assert _kernels(flat) == ["canon", "flat"]

    single = tmp_path / "single_bf16.csv"
    _write_csv(single, _BF16_COLS, [_bf16_row(72, "env_single")])
    monkeypatch.setenv("AITER_CONFIG_GEMM_BF16", str(single))
    assert resolve() == str(single)

    first = tmp_path / "first_bf16.csv"
    second = tmp_path / "second_bf16.csv"
    _write_csv(first, _BF16_COLS, [_bf16_row(80, "env_first")])
    _write_csv(second, _BF16_COLS, [_bf16_row(88, "env_second")])
    monkeypatch.setenv("AITER_CONFIG_GEMM_BF16", f"{first}{os.pathsep}{second}")
    merged = resolve()
    assert Path(merged).name == "bf16_tuned_gemm.csv"
    assert _kernels(merged) == ["env_first", "env_second"]
    assert config.calls == 3


def test_subclass_accepting_output_name_gets_scoped_name(core, tmp_path, monkeypatch):
    """A subclass with the output_name parameter receives it only for merges
    in model-scoped mode, and never for single-path env values."""

    class _ScopedConfig(core.AITER_CONFIG):
        def __init__(self):
            super().__init__()
            self.calls = []

        def update_config_files(
            self, file_path, merge_name, env_name=None, output_name=None
        ):
            self.calls.append(output_name)
            return super().update_config_files(
                file_path, merge_name, env_name, output_name=output_name
            )

    config = _ScopedConfig()
    default_file = str(
        Path(core.AITER_ROOT_DIR) / "aiter" / "configs" / "bf16_tuned_gemm.csv"
    )

    def resolve():
        core.AITER_CONFIG.get_config_file.cache_clear()
        return config.get_config_file(
            "AITER_CONFIG_GEMM_BF16", default_file, "bf16_tuned_gemm"
        )

    config.set_model_key("muse_spark_open")
    scoped = resolve()
    assert Path(scoped).name == "bf16_tuned_gemm__muse_spark_open.csv"
    assert _kernels(scoped) == ["canon", "common", "family"]
    assert config.calls[-1] == "bf16_tuned_gemm__muse_spark_open"

    single = tmp_path / "single_bf16.csv"
    _write_csv(single, _BF16_COLS, [_bf16_row(72, "env_single")])
    monkeypatch.setenv("AITER_CONFIG_GEMM_BF16", str(single))
    assert resolve() == str(single)
    assert config.calls[-1] is None

    first = tmp_path / "first_bf16.csv"
    second = tmp_path / "second_bf16.csv"
    _write_csv(first, _BF16_COLS, [_bf16_row(80, "env_first")])
    _write_csv(second, _BF16_COLS, [_bf16_row(88, "env_second")])
    monkeypatch.setenv("AITER_CONFIG_GEMM_BF16", f"{first}{os.pathsep}{second}")
    merged = resolve()
    assert Path(merged).name == "bf16_tuned_gemm__muse_spark_open.csv"
    assert _kernels(merged) == ["env_first", "env_second"]
    assert config.calls[-1] == "bf16_tuned_gemm__muse_spark_open"

    config.set_model_key(None)
    monkeypatch.delenv("AITER_CONFIG_GEMM_BF16")
    legacy = resolve()
    assert Path(legacy).name == "bf16_tuned_gemm.csv"
    assert config.calls[-1] is None


def test_mxfp8_subclass_accepts_and_forwards_output_name():
    """The in-tree _Mxfp8Config override keeps the shared merger's output_name."""
    common = _REPO / "aiter" / "ops" / "mxfp8fp4gemm_common.py"
    tree = ast.parse(common.read_text())
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "_Mxfp8Config"
    )
    update = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "update_config_files"
    )
    assert [arg.arg for arg in update.args.args] == [
        "self",
        "file_path",
        "merge_name",
        "env_name",
        "output_name",
    ]
    assert len(update.args.defaults) == 2
    super_call = next(
        node
        for node in ast.walk(update)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "update_config_files"
    )
    keywords = {kw.arg: ast.unparse(kw.value) for kw in super_call.keywords}
    assert keywords["output_name"] == "output_name"


def test_model_key_is_shared_by_subclass_instances(core, monkeypatch):
    """A separate AITER_CONFIG subclass instance uses the process-level key."""

    class _OtherConfig(core.AITER_CONFIG):
        pass

    other = _OtherConfig()
    assert other.model_key is None
    cleared = core.AITER_CONFIGS.set_model_key("muse_spark_open")
    assert isinstance(cleared, list)
    assert other.model_key == "muse_spark_open"
    default_file = str(
        Path(core.AITER_ROOT_DIR) / "aiter" / "configs" / "bf16_tuned_gemm.csv"
    )
    core.AITER_CONFIG.get_config_file.cache_clear()
    scoped = other.get_config_file(
        "AITER_CONFIG_GEMM_BF16", default_file, "bf16_tuned_gemm"
    )
    assert Path(scoped).name == "bf16_tuned_gemm__muse_spark_open.csv"
    assert _kernels(scoped) == ["canon", "common", "family"]

    core.AITER_CONFIGS.set_model_key(None)
    assert other.model_key is None
    core.AITER_CONFIG.get_config_file.cache_clear()
    legacy = other.get_config_file(
        "AITER_CONFIG_GEMM_BF16", default_file, "bf16_tuned_gemm"
    )
    assert Path(legacy).name == "bf16_tuned_gemm.csv"
    assert _kernels(legacy) == ["canon", "flat"]


def _mxfp8_class(core):
    import logging

    import pandas as pd

    common = _REPO / "aiter" / "ops" / "mxfp8fp4gemm_common.py"
    tree = ast.parse(common.read_text())
    keys_assign = next(
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "_MXFP8_GEMM_CONFIG_KEYS"
            for target in node.targets
        )
    )
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "_Mxfp8Config"
    )
    namespace = {
        "AITER_CONFIG": core.AITER_CONFIG,
        "os": os,
        "pd": pd,
        "Path": Path,
        "logger": logging.getLogger("test_mxfp8_config"),
    }
    exec(  # noqa: S102 - execute the in-tree config class against this core
        compile(
            ast.Module(body=[keys_assign, cls], type_ignores=[]),
            "mxfp8fp4gemm_common.py",
            "exec",
        ),
        namespace,
    )
    return namespace["_Mxfp8Config"]


def test_mxfp8_config_instance_follows_process_model_key(core, tmp_path, monkeypatch):
    """The separate _Mxfp8Config instance scopes its merges with set_model_key
    called on AITER_CONFIGS."""
    mxfp8 = _mxfp8_class(core)
    config = mxfp8()
    default_file = str(
        Path(core.AITER_ROOT_DIR) / "aiter" / "configs" / "mxfp8fp4_asm_tuned_gemm.csv"
    )
    env_name = "AITER_CONFIG_GEMM_MXFP8FP4"
    monkeypatch.delenv(env_name, raising=False)

    core.AITER_CONFIGS.set_model_key("muse_spark_open")
    assert config.model_key == "muse_spark_open"
    core.AITER_CONFIG.get_config_file.cache_clear()
    # No MXFP8 table under common/ or models/<key>/: canonical default is used.
    assert (
        config.get_config_file(env_name, default_file, "mxfp8fp4_asm_tuned_gemm")
        == default_file
    )

    header = "gfx,M,N,K,b_intype,a_preshuffle,outdtype,splitK,kernelName,us\n"
    first = tmp_path / "first_mxfp8.csv"
    second = tmp_path / "second_mxfp8.csv"
    first.write_text(
        header + "gfx950,64,4608,8192,mxfp8,0,torch.bfloat16,1,probe_first,10.0\n"
    )
    second.write_text(
        header + "gfx950,128,4608,8192,mxfp8,0,torch.bfloat16,1,probe_second,10.0\n"
    )
    monkeypatch.setenv(env_name, f"{first}{os.pathsep}{second}")
    core.AITER_CONFIG.get_config_file.cache_clear()
    merged = config.get_config_file(env_name, default_file, "mxfp8fp4_asm_tuned_gemm")
    assert Path(merged).name == "mxfp8fp4_asm_tuned_gemm__muse_spark_open.csv"
    assert _kernels(merged) == ["probe_first", "probe_second"]

    core.AITER_CONFIGS.set_model_key(None)
    core.AITER_CONFIG.get_config_file.cache_clear()
    merged_legacy = config.get_config_file(
        env_name, default_file, "mxfp8fp4_asm_tuned_gemm"
    )
    assert Path(merged_legacy).name == "mxfp8fp4_asm_tuned_gemm.csv"
    assert _kernels(merged_legacy) == ["probe_first", "probe_second"]


def test_set_model_key_invalidates_legacy_and_moev2_tables(core, monkeypatch):
    """set_model_key drops the legacy and MoE v2 FMoE table caches too."""
    calls = []
    fused_moe = types.ModuleType("aiter.fused_moe")
    fused_moe.cfg_2stages = {"stale": 1}
    fused_moe.cfg_2stages_by_file = {"stale": 1}

    def _clear_2stage():
        calls.append("fused_moe")

    def _get_2stage_cfgs():
        return None

    _get_2stage_cfgs.cache_clear = _clear_2stage
    fused_moe.get_2stage_cfgs = _get_2stage_cfgs
    monkeypatch.setitem(sys.modules, "aiter.fused_moe", fused_moe)

    moev2_tuned = types.ModuleType("aiter.moev2.dispatch.tuned")
    moev2_tuned.clear_cache = lambda: calls.append("moev2")
    monkeypatch.setitem(sys.modules, "aiter.moev2.dispatch.tuned", moev2_tuned)

    cleared = core.AITER_CONFIGS.set_model_key("muse_spark_open")
    assert fused_moe.cfg_2stages is None
    assert fused_moe.cfg_2stages_by_file == {}
    assert "aiter.fused_moe.cfg_2stages" in cleared
    assert "aiter.fused_moe.get_2stage_cfgs" in cleared
    assert "aiter.moev2.dispatch.tuned.clear_cache" in cleared
    assert calls == ["fused_moe", "moev2"]
    core.AITER_CONFIGS.set_model_key(None)
