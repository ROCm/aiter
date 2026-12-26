# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import importlib
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if (REPO_ROOT / "csrc").is_dir():
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
else:
    importlib.import_module("aiter.jit.core")

cpp_itfs_utils = importlib.import_module("csrc.cpp_itfs.utils")
pa = importlib.import_module("csrc.cpp_itfs.pa.pa")
pa_ragged = importlib.import_module("csrc.cpp_itfs.pa.pa_ragged")
pa_v1 = importlib.import_module("csrc.cpp_itfs.pa.pa_v1")


@pytest.fixture(autouse=True)
def _clear_gpu_arch_cache():
    cpp_itfs_utils.get_gpu_arch.cache_clear()
    try:
        yield
    finally:
        cpp_itfs_utils.get_gpu_arch.cache_clear()


@pytest.mark.parametrize(
    ("gpu_archs", "expected"),
    [
        ("gfx908", ["gfx908"]),
        ("gfx908:sramecc+:xnack-", ["gfx908"]),
        ("gfx908;gfx942", ["gfx908", "gfx942"]),
        ("gfx942", ["gfx942"]),
    ],
)
def test_validate_and_update_archs_allows_gfx908(monkeypatch, gpu_archs, expected):
    """GPU-less check that cpp_itfs allows gfx908 (including target-id features and multi-arch)."""
    monkeypatch.setenv("GPU_ARCHS", gpu_archs)
    assert cpp_itfs_utils.validate_and_update_archs() == expected


def test_validate_and_update_archs_rejects_unknown_arch(monkeypatch):
    monkeypatch.setenv("GPU_ARCHS", "gfx999")
    with pytest.raises(AssertionError, match="invalid or not supported"):
        cpp_itfs_utils.validate_and_update_archs()


@pytest.mark.parametrize(
    ("module", "kwargs"),
    [
        (
            pa,
            {
                "gqa_ratio": 4,
                "head_size": 128,
                "npar_loops": 1,
                "dtype": "__hip_bfloat16",
                "kv_dtype": "__hip_bfloat16",
                "fp8_kv_dtype": "auto",
                "out_dtype": "__hip_bfloat16",
                "block_size": 16,
                "alibi_enabled": "false",
            },
        ),
        (
            pa_v1,
            {
                "gqa_ratio": 4,
                "head_size": 128,
                "npar_loops": 1,
                "dtype": "__hip_bfloat16",
                "kv_dtype": "__hip_bfloat16",
                "fp8_kv_dtype": "auto",
                "out_dtype": "__hip_bfloat16",
                "block_size": 16,
                "alibi_enabled": False,
                "logits_soft_cap_enabled": False,
            },
        ),
        (
            pa_ragged,
            {
                "gqa_ratio": 4,
                "head_size": 128,
                "npar_loops": 1,
                "dtype": "__hip_bfloat16",
                "kv_dtype": "__hip_bfloat16",
                "fp8_kv_dtype": "auto",
                "out_dtype": "__hip_bfloat16",
                "block_size": 16,
            },
        ),
    ],
)
def test_pa_compile_fails_fast_on_gfx908(monkeypatch, module, kwargs):
    """PA cpp_itfs modules must fail fast on gfx908 instead of compiling UNREACHABLE_CODE stubs."""
    monkeypatch.setenv("GPU_ARCHS", "gfx908")
    called = False

    def _forbid_compile(*args, **kw):
        nonlocal called
        called = True
        raise AssertionError("compile_template_op must not be reached on gfx908")

    monkeypatch.setattr(module, "compile_template_op", _forbid_compile)
    with pytest.raises(RuntimeError, match="only support"):
        module.compile(**kwargs)
    assert not called


def test_validate_pa_archs_runtime_rejects_gfx908_even_in_multiarch(monkeypatch):
    monkeypatch.setenv("GPU_ARCHS", "gfx908;gfx942")
    monkeypatch.setattr(pa, "get_gfx_runtime", lambda: "gfx908")
    # Build-time multi-arch check allows gfx908;gfx942 because gfx942 is supported...
    assert pa.validate_pa_archs("paged_attention_rocm") == ["gfx908", "gfx942"]
    # ...but runtime launch on an actual gfx908 device still fails fast.
    with pytest.raises(RuntimeError, match="current device arch is 'gfx908'"):
        pa.validate_pa_archs("paged_attention_rocm", check_runtime=True)


def test_validate_pa_archs_allows_supported_cdna2_plus(monkeypatch):
    for arch in ("gfx90a", "gfx942", "gfx950"):
        cpp_itfs_utils.get_gpu_arch.cache_clear()
        monkeypatch.setenv("GPU_ARCHS", arch)
        monkeypatch.setattr(pa, "get_gfx_runtime", lambda a=arch: a)
        assert pa.validate_pa_archs("paged_attention_rocm", check_runtime=True) == [
            arch
        ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
