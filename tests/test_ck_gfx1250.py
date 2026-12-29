# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only tests: CK modules are neither built nor loaded for gfx1250."""

import os

import pytest

from aiter.jit import core
from aiter.jit.utils import arch_fallback

GFX1250 = ["gfx1250", "gfx1250-strict"]


@pytest.fixture(autouse=True)
def _clear_cache():
    core._reject_ck_on_gfx1250.cache_clear()
    yield
    core._reject_ck_on_gfx1250.cache_clear()


@pytest.fixture
def loads(monkeypatch):
    """Fail the test's op if it gets as far as loading or building a module."""
    calls = []

    def get_module(name):
        calls.append(name)
        raise RuntimeError("loaded")

    monkeypatch.setattr(core, "get_module", get_module)
    monkeypatch.setattr(core, "_jit_build_module", get_module)
    # Call the op directly: the torch dispatcher needs a GPU.
    monkeypatch.setattr(core, "torch_compile_guard", lambda **_: lambda f: f)
    return calls


def _op(module, gen_func=None):
    def f() -> None: ...

    return core.compile_ops(module, gen_func=gen_func)(f)


def test_ck_modules():
    ck = core._ck_modules()
    assert {
        "module_attention",
        "module_gemm_a8w8_blockscale",
        "module_mha_varlen_fwd",
        "module_moe_ck2stages",
        "module_moe_cktile2stages",
        "module_moe_sorting",
        "module_moe_topk_ck",
        "module_vsa_sparse_attention",
    } <= ck
    # These only use ck_tile_shim.h, or are OPUS or ASM. gfx1250 needs them.
    assert not ck & {
        "module_moe_asm",
        "module_quant",
        "module_rmsnorm_quant",
        "module_rope_1c_cached_fwd",
        "module_sample",
        "module_deepgemm_opus",
        "module_fmha_v3_fwd",
        "module_gemm_a8w8_asm",
    }


@pytest.mark.parametrize("rebuild", [0, 1])
@pytest.mark.parametrize("arch", GFX1250)
def test_ck_call_is_rejected(monkeypatch, loads, arch, rebuild):
    monkeypatch.setattr(core, "get_gfx_runtime", lambda: arch)
    monkeypatch.setattr(core, "AITER_REBUILD", rebuild)
    generated = []

    with pytest.raises(RuntimeError, match=f"CK is not supported on {arch}"):
        _op("module_moe_ck2stages", lambda: generated.append(1) or {})()
    assert generated == loads == []


@pytest.mark.parametrize(
    ("arch", "module"),
    [("gfx950", "module_gemm_a8w8"), ("gfx1250", "module_moe_asm")],
)
def test_other_calls_load_the_module(monkeypatch, loads, arch, module):
    monkeypatch.setattr(core, "get_gfx_runtime", lambda: arch)
    monkeypatch.setattr(core, "AITER_REBUILD", 0)

    with pytest.raises(RuntimeError, match="loaded"):
        _op(module)()
    assert loads == [module]


@pytest.mark.parametrize(
    ("module", "expected"),
    [("module_gemm_a8w8", "gfx942;gfx950"), ("module_quant", "gfx942;gfx950;gfx1250")],
)
def test_jit_build_archs(monkeypatch, module, expected):
    before = "gfx942;gfx950;gfx1250"
    monkeypatch.setenv("GPU_ARCHS", before)
    core.get_gfx.cache_clear()

    with core._ck_build_archs(module):
        assert os.environ["GPU_ARCHS"] == expected
        assert core.get_gfx() == expected.split(";")[-1]
    assert os.environ["GPU_ARCHS"] == before
    assert core.get_gfx() == "gfx1250"


@pytest.mark.parametrize("ok", [True, False])
def test_build_and_install(tmp_path, ok):
    def build(name, archs, out_dir):
        if ok:
            with open(os.path.join(out_dir, name + ".so"), "w") as f:
                f.write(";".join(archs))
        return arch_fallback.Build(ok, "log")

    archs = core._ck_archs(["gfx942", "gfx950", *GFX1250])
    log = arch_fallback.build_and_install("m", archs, build, str(tmp_path), ".so")

    assert log == (None if ok else "log")
    built = [p.read_text() for p in tmp_path.iterdir()]
    assert built == (["gfx942;gfx950"] if ok else [])
