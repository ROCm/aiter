# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only tests for rebuilding modules without the archs they do not support."""

import json
import struct
import sys
import threading
from pathlib import Path

import pytest

# Import the utility directly, without importing GPU-dependent aiter ops.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aiter" / "jit" / "utils"))
import arch_fallback
from arch_fallback import COMPILE_ERROR, NO_KERNELS, Build, Module
from device_kernels import archs_without_kernels, count_kernels

ARCHS = ["gfx942", "gfx950", "gfx1250", "gfx1350"]


def _error(*archs):
    return "".join(f"1 error generated when compiling for {a}.\n" for a in archs)


class FakeCompiler:
    """Fail when an unsupported arch, or a conflicting set of archs, is built."""

    def __init__(self, unsupported=(), conflict=None, conflict_log="", no_kernels=()):
        self.unsupported = set(unsupported)
        self.no_kernels = set(no_kernels)
        self.conflict = conflict
        self.conflict_log = conflict_log
        self.calls = []
        self._lock = threading.Lock()

    def __call__(self, name, archs, out_dir):
        with self._lock:
            self.calls.append(tuple(archs))
        if self.unsupported & set(archs):
            return Build(False, "unnamed backend error")
        if self.conflict and self.conflict <= set(archs):
            return Build(False, self.conflict_log)
        Path(out_dir).mkdir(parents=True)
        (Path(out_dir) / f"{name}.so").write_text(";".join(archs))
        return Build(True, "")

    def count(self, so_path):
        return len(set(Path(so_path).read_text().split(";")) - self.no_kernels)


def _rebuild(tmp_path, compiler, log="", archs=ARCHS, empty=None, **kwargs):
    failures = {} if empty else {"module_x": log}
    modules = arch_fallback.rebuild_modules(
        failures,
        {"module_x": empty} if empty else {},
        archs,
        compiler,
        compiler.count,
        str(tmp_path),
        ".so",
        4,
        **kwargs,
    )
    module = modules["module_x"]
    assert (tmp_path / "module_x.so").read_text() == ";".join(module.archs)
    assert [p.name for p in tmp_path.iterdir()] == ["module_x.so"]
    return module


def test_packs_only_the_archs_that_pass(tmp_path):
    compiler = FakeCompiler(unsupported=["gfx1250", "gfx1350"])

    assert _rebuild(tmp_path, compiler).archs == ["gfx942", "gfx950"]
    assert sorted(compiler.calls[:4]) == sorted((a,) for a in ARCHS)
    assert compiler.calls[4:] == [("gfx942", "gfx950")]


def test_any_arch_can_be_skipped(tmp_path):
    compiler = FakeCompiler(unsupported=["gfx942"])

    assert _rebuild(tmp_path, compiler).archs == ["gfx950", "gfx1250", "gfx1350"]


def test_single_passing_arch_is_not_built_twice(tmp_path):
    compiler = FakeCompiler(unsupported=["gfx942", "gfx1250", "gfx1350"])

    assert _rebuild(tmp_path, compiler).archs == ["gfx950"]
    assert len(compiler.calls) == 4


def test_no_passing_arch_fails_the_build(tmp_path):
    with pytest.raises(RuntimeError, match="(?s)module_x: does not build for any"):
        _rebuild(tmp_path, FakeCompiler(unsupported=ARCHS))
    assert not list(tmp_path.iterdir())


def test_required_arch_fails_the_build(tmp_path):
    compiler = FakeCompiler(unsupported=["gfx950", "gfx1250"])

    with pytest.raises(RuntimeError, match="required gfx950"):
        _rebuild(tmp_path, compiler, required=["gfx942", "gfx950"])
    assert len(compiler.calls) == 4


def test_required_arch_that_is_not_built_is_ignored(tmp_path):
    compiler = FakeCompiler(unsupported=["gfx1250"])

    module = _rebuild(
        tmp_path, compiler, archs=["gfx950", "gfx1250"], required=["gfx942", "gfx950"]
    )

    assert module == Module(["gfx950"], {"gfx1250": COMPILE_ERROR})


def test_archs_that_only_fail_together_use_the_log(tmp_path):
    log = "\x1b[31m2 warnings and 1 error generated when compiling for gfx1250.\x1b[0m"
    compiler = FakeCompiler(conflict={"gfx942", "gfx1250"}, conflict_log=log)

    assert _rebuild(tmp_path, compiler, log).archs == ["gfx942", "gfx950", "gfx1350"]
    assert compiler.calls[4:] == [("gfx942", "gfx950", "gfx1350")]


def test_pack_failure_drops_the_named_arch(tmp_path):
    compiler = FakeCompiler(
        unsupported=["gfx1350"],
        conflict={"gfx942", "gfx1250"},
        conflict_log=_error("gfx1250"),
    )

    assert _rebuild(tmp_path, compiler).archs == ["gfx942", "gfx950"]


def test_transient_failure_keeps_every_arch(tmp_path):
    assert _rebuild(tmp_path, FakeCompiler(), "Killed") == Module(ARCHS, {})


@pytest.mark.parametrize("log", ["unnamed backend error", _error(*ARCHS)])
def test_unexplained_pack_failure_fails_the_build(tmp_path, log):
    compiler = FakeCompiler(conflict={"gfx942", "gfx950"}, conflict_log=log)

    with pytest.raises(RuntimeError, match="does not build for the archs that pass"):
        _rebuild(tmp_path, compiler, log)


def test_archs_with_errors_ignores_warnings():
    log = "3 warnings generated when compiling for gfx942.\n" + _error("gfx1250-strict")

    assert arch_fallback.archs_with_errors(log) == {"gfx1250-strict"}


def test_built_module_drops_the_archs_with_empty_kernels(tmp_path):
    compiler = FakeCompiler(no_kernels=["gfx942", "gfx1250"])

    # A source that guards its kernels by arch does not break a required arch.
    module = _rebuild(
        tmp_path, compiler, empty=["gfx942", "gfx1250"], required=["gfx942"]
    )

    assert module.archs == ["gfx950", "gfx1350"]
    assert module.unsupported == {"gfx942": NO_KERNELS, "gfx1250": NO_KERNELS}
    assert compiler.calls == [("gfx950", "gfx1350")]


def test_failed_module_drops_the_archs_with_empty_kernels(tmp_path):
    compiler = FakeCompiler(unsupported=["gfx1350"], no_kernels=["gfx1250"])

    module = _rebuild(tmp_path, compiler)

    assert module.archs == ["gfx942", "gfx950"]
    assert module.unsupported == {"gfx1350": COMPILE_ERROR, "gfx1250": NO_KERNELS}


def test_host_only_module_supports_every_arch():
    assert archs_without_kernels({"gfx942": 0, "gfx950": 0}) == []
    assert archs_without_kernels({"gfx942": 0, "gfx950": 3}) == ["gfx942"]


def test_record_has_only_the_archs_that_can_never_be_built(tmp_path):
    modules = {
        "module_full": Module(ARCHS, {}),
        "module_together": Module(["gfx942", "gfx950", "gfx1350"], {}),
        "module_x": Module(["gfx942"], {"gfx1250": COMPILE_ERROR}),
    }

    arch_fallback.write_record(modules, str(tmp_path))
    record = json.loads((tmp_path / arch_fallback.RECORD_NAME).read_text())
    summary = arch_fallback.format_summary(modules, ARCHS)

    assert record == {"module_x": {"gfx1250": COMPILE_ERROR}}
    assert "module_full" not in summary
    assert "module_together: has gfx942;gfx950;gfx1350, skipped gfx1250 (" in summary
    assert (
        arch_fallback.format_summary({"module_full": modules["module_full"]}, ARCHS)
        == ""
    )


# Kernels as clang 24 compiles them: a body that is compiled out, and
# __builtin_trap(), which some sources use for an arch they do not support.
_GFX1250_SETUP = [0xB9800641, 1, 0xBEC00180, 0x7E000000, 0xEE174040, 0x40000, 0]
_PRELOAD = [0xC0060080, 0, 0xBF8CC07F, 0xBF82003C] + [0xBF800000] * 60
_WORK = [0xC0060000, 0, 0x7E020281, 0xBF8CC07F, 0xDC708000, 0x100, 0xBF810000]


def _code_object(kernels):
    """Return a minimal AMDGPU ELF with one function per kernel."""
    code, names, symbols = b"", b"\0", b"\0" * 24
    for i, words in enumerate(kernels):
        name = f"kernel_{i}".encode()
        size = 4 * len(words)
        for suffix, info in ((b"", 0x12), (b".kd", 0x11)):
            symbols += struct.pack("<IBBHQQ", len(names), info, 0, 1, len(code), size)
            names += name + suffix + b"\0"
        code += struct.pack(f"<{len(words)}I", *words)
    blobs = [b"", code, names, symbols]
    offsets = [64 + sum(map(len, blobs[:i])) for i in range(len(blobs))]
    kinds = [(0, 0), (1, 0), (3, 0), (2, 2)]
    headers = b"".join(
        struct.pack("<IIQQQQIIQQ", 0, kind, 0, 0, offset, len(blob), link, 0, 0, 0)
        for (kind, link), offset, blob in zip(kinds, offsets, blobs)
    )
    elf = bytearray(64)
    elf[:4] = b"\x7fELF"
    struct.pack_into("<Q", elf, 40, 64 + sum(map(len, blobs)))
    struct.pack_into("<H", elf, 60, len(blobs))
    return bytes(elf) + b"".join(blobs) + headers


def test_count_kernels_finds_empty_kernels(tmp_path):
    codes = {
        "gfx942:sramecc+": _code_object(
            [_WORK, _PRELOAD + _WORK, [0xBF810000], _PRELOAD + [0xBF920002]]
        ),
        "gfx1250": _code_object(
            [_GFX1250_SETUP + [0xBFB00000], _GFX1250_SETUP + [0xBF900002]]
        ),
        "gfx1250-strict": _code_object([_GFX1250_SETUP + _WORK[:-1] + [0xBFB00000]]),
    }
    ids = [f"hipv4-amdgcn-amd-amdhsa--{arch}".encode() for arch in codes]
    offset = 32 + sum(24 + len(i) for i in ids)
    entries, data = b"", b""
    for target, code in zip(ids, codes.values()):
        entries += struct.pack("<QQQ", offset + len(data), len(code), len(target))
        entries += target
        data += code
    header = b"__CLANG_OFFLOAD_BUNDLE__" + struct.pack("<Q", len(ids))
    so_path = tmp_path / "module_x.so"
    so_path.write_bytes(b"host code" + header + entries + data)

    assert count_kernels(str(so_path)) == {
        "gfx942": (2, 2),
        "gfx1250": (0, 2),
        "gfx1250-strict": (1, 0),
    }
