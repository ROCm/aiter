# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only coverage for AITER_JIT_PREBUILT_ONLY and the read-only JIT dir errors.

Needs no GPU, ROCm or built AITER. ``build_module`` and its small helpers are
taken from ``aiter/jit/core.py`` and run against the real ``FileBaton`` and
``mp_lock``, so importing the ROCm extension machinery is not required.
"""

import ast
import errno
import functools
import importlib.util
import logging
import multiprocessing
import os
import re
import stat
import sys
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

_REPO = Path(__file__).resolve().parents[1]
_CORE = _REPO / "aiter/jit/core.py"
_FUNCTIONS = (
    "_atoi_flag",
    "env_flag_atoi",
    "mp_lock",
    "_jit_dir_label",
    "_jit_dir_not_writable",
    "build_module",
)
_BUILD_ARGS = {
    "srcs": [],
    "flags_extra_cc": [],
    "flags_extra_hip": [],
    "blob_gen_cmd": [],
    "extra_include": [],
    "extra_ldflags": [],
    "verbose": False,
    "is_python_module": True,
    "is_standalone": False,
    "torch_exclude": False,
    "third_party": [],
}


def _load_file_baton():
    # Standard library only, so it loads without the aiter package.
    path = _REPO / "aiter/jit/utils/file_baton.py"
    spec = importlib.util.spec_from_file_location("_aiter_file_baton", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


file_baton = _load_file_baton()


def _core_namespace(jit_dir):
    source = _CORE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_CORE))
    wanted = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in _FUNCTIONS
    ]
    namespace = {
        "functools": functools,
        "re": re,
        "os": os,
        "time": time,
        "multiprocessing": multiprocessing,
        "logger": logging.getLogger("aiter-test"),
        "Callable": object,
        "FileBaton": file_baton.FileBaton,
        "BatonDirNotWritableError": file_baton.BatonDirNotWritableError,
        "NOT_WRITABLE_ERRNOS": file_baton.NOT_WRITABLE_ERRNOS,
        "JIT_LIB_EXT": ".so",
        "AITER_LOG_MORE": 0,
        "bd_dir": str(jit_dir / "build"),
        "get_user_jit_dir": lambda: str(jit_dir),
        "clone_3rdparty": Mock(),
    }
    code = compile(ast.Module(body=wanted, type_ignores=[]), str(_CORE), "exec")
    # Only checked-in functions run here, to keep CPU tests independent of ROCm.
    exec(code, namespace)  # noqa: S102
    return namespace


@pytest.fixture
def jit_env(tmp_path, monkeypatch):
    monkeypatch.delenv("AITER_JIT_PREBUILT_ONLY", raising=False)
    monkeypatch.setenv("AITER_JIT_DIR", str(tmp_path))
    return tmp_path


def _build(namespace, md_name="module_rmsnorm_quant"):
    return namespace["build_module"](md_name, **_BUILD_ARGS)


def test_prebuilt_only_raises_before_taking_the_lock(jit_env, monkeypatch):
    monkeypatch.setenv("AITER_JIT_PREBUILT_ONLY", "1")
    namespace = _core_namespace(jit_env)
    namespace["mp_lock"] = Mock(side_effect=AssertionError("lock must not be taken"))

    with pytest.raises(ModuleNotFoundError) as info:
        _build(namespace)

    assert str(info.value).startswith(
        f"module module_rmsnorm_quant is not prebuilt in AITER_JIT_DIR={jit_env}"
    )
    assert info.value.name == "module_rmsnorm_quant"
    namespace["mp_lock"].assert_not_called()
    # Nothing was created in the JIT dir, not even build/.
    assert list(jit_env.iterdir()) == []


@pytest.mark.parametrize("value", ["0", "", "00"])
def test_prebuilt_only_off_still_reaches_the_lock(jit_env, monkeypatch, value):
    monkeypatch.setenv("AITER_JIT_PREBUILT_ONLY", value)
    namespace = _core_namespace(jit_env)
    reached = Mock()
    namespace["mp_lock"] = reached

    _build(namespace)

    reached.assert_called_once()
    assert (jit_env / "build").is_dir()


def test_prebuilt_only_reports_a_module_built_for_another_arch(jit_env, monkeypatch):
    monkeypatch.setenv("AITER_JIT_PREBUILT_ONLY", "1")
    (jit_env / "module_rmsnorm_quant.so").write_bytes(b"x")
    namespace = _core_namespace(jit_env)

    with pytest.raises(ModuleNotFoundError, match="was not built for the running"):
        _build(namespace)


def test_prebuilt_only_names_the_dir_when_aiter_jit_dir_is_unset(jit_env, monkeypatch):
    monkeypatch.setenv("AITER_JIT_PREBUILT_ONLY", "1")
    monkeypatch.delenv("AITER_JIT_DIR")
    namespace = _core_namespace(jit_env)

    with pytest.raises(ModuleNotFoundError, match=f"in the JIT dir {jit_env}"):
        _build(namespace)


def _read_only_lock_dir(monkeypatch, err):
    """Make creating any lock file fail the way a read-only mount does."""
    real_open = os.open

    def fake_open(path, flags, *args, **kwargs):
        if os.path.basename(path).startswith("lock_"):
            raise OSError(err, os.strerror(err), path)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", fake_open)


@pytest.mark.parametrize("err", [errno.EROFS, errno.EACCES])
def test_unwritable_lock_names_module_and_dir(jit_env, monkeypatch, err):
    (jit_env / "build").mkdir()
    _read_only_lock_dir(monkeypatch, err)
    namespace = _core_namespace(jit_env)

    with pytest.raises(PermissionError) as info:
        _build(namespace)

    message = str(info.value)
    assert "module_rmsnorm_quant" in message
    assert f"{jit_env}/build/lock_module_rmsnorm_quant" in message
    assert f"AITER_JIT_DIR={jit_env}" in message
    assert "AITER_JIT_PREBUILT_ONLY=1" in message
    assert isinstance(info.value.__cause__, file_baton.BatonDirNotWritableError)
    assert info.value.errno == err


def test_other_lock_errors_are_not_relabelled(jit_env, monkeypatch):
    (jit_env / "build").mkdir()
    _read_only_lock_dir(monkeypatch, errno.ENOSPC)
    namespace = _core_namespace(jit_env)

    with pytest.raises(OSError) as info:
        _build(namespace)

    assert info.value.errno == errno.ENOSPC
    assert not isinstance(info.value, PermissionError)


def test_missing_build_dir_in_unwritable_jit_dir_names_module(jit_env, monkeypatch):
    def refuse(path, *args, **kwargs):
        raise OSError(errno.EROFS, os.strerror(errno.EROFS), path)

    namespace = _core_namespace(jit_env)
    monkeypatch.setattr(os, "makedirs", refuse)

    with pytest.raises(PermissionError, match="module_rmsnorm_quant") as info:
        _build(namespace)

    assert f"{jit_env}/build" in str(info.value)


@pytest.mark.parametrize(
    "err, exc_type",
    [
        (errno.ENOSPC, OSError),
        (errno.ENOTDIR, NotADirectoryError),
        (errno.EIO, OSError),
    ],
)
def test_makedirs_errors_other_than_not_writable_propagate_unchanged(
    jit_env, monkeypatch, err, exc_type
):
    def refuse(path, *args, **kwargs):
        raise exc_type(err, os.strerror(err), path)

    namespace = _core_namespace(jit_env)
    monkeypatch.setattr(os, "makedirs", refuse)

    with pytest.raises(OSError) as info:
        _build(namespace)

    assert type(info.value) is exc_type
    assert info.value.errno == err
    assert not isinstance(info.value, PermissionError)


@pytest.mark.parametrize("err", [errno.EACCES, errno.EPERM, errno.EROFS])
def test_makedirs_not_writable_errors_are_relabelled(jit_env, monkeypatch, err):
    def refuse(path, *args, **kwargs):
        raise OSError(err, os.strerror(err), path)

    namespace = _core_namespace(jit_env)
    monkeypatch.setattr(os, "makedirs", refuse)

    with pytest.raises(PermissionError, match="module_rmsnorm_quant") as info:
        _build(namespace)

    assert info.value.errno == err


def _make_read_only(path):
    path.chmod(stat.S_IRUSR | stat.S_IXUSR)
    if os.access(path, os.W_OK):
        pytest.skip("directory permissions do not bind this user (root)")


def test_mode_555_build_dir_gives_a_clear_error(jit_env):
    build = jit_env / "build"
    build.mkdir()
    _make_read_only(build)
    try:
        namespace = _core_namespace(jit_env)
        with pytest.raises(PermissionError) as info:
            _build(namespace)
        assert "module_rmsnorm_quant" in str(info.value)
        assert str(build) in str(info.value)
    finally:
        build.chmod(0o755)


def test_mode_555_jit_dir_without_build_gives_a_clear_error(jit_env):
    _make_read_only(jit_env)
    try:
        namespace = _core_namespace(jit_env)
        with pytest.raises(PermissionError) as info:
            _build(namespace)
        assert "module_rmsnorm_quant" in str(info.value)
        assert str(jit_env / "build") in str(info.value)
    finally:
        jit_env.chmod(0o755)


def test_baton_still_reports_a_held_lock_as_busy(tmp_path):
    first = file_baton.FileBaton(str(tmp_path / "lock_x"))
    second = file_baton.FileBaton(str(tmp_path / "lock_x"))
    assert first.try_acquire() is True
    assert second.try_acquire() is False
    first.release()
    assert second.try_acquire() is True
    second.release()
