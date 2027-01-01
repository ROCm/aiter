# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""GPU-less compile and preprocessor regression checks for v_pk_mul_f32 arch guards."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GUARDED_FILES = [
    "csrc/include/aiter_opus_plus.h",
    "csrc/kernels/activation_kernels.cu",
    "csrc/kernels/fused_qk_norm.cu",
    "csrc/kernels/fused_qk_rmsnorm_group_quant.cu",
    "csrc/kernels/rmsnorm_quant_kernels.cu",
]


def _find_hipcc() -> str | None:
    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
    candidate = Path(rocm_path) / "bin" / "hipcc"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return shutil.which("hipcc")


def _find_cpp() -> str | None:
    for tool in ("clang++", "g++", "cpp"):
        found = shutil.which(tool)
        if found:
            return found
    return _find_hipcc()


@pytest.mark.parametrize("rel_path", GUARDED_FILES)
@pytest.mark.parametrize(
    ("arch_macro", "expect_pk_mul"),
    [
        ("__gfx906__", False),
        ("__gfx908__", False),
        ("__gfx90a__", True),
        ("__gfx942__", True),
        ("__gfx950__", True),
    ],
)
def test_v_pk_mul_f32_guard_preprocessing(
    rel_path: str, arch_macro: str, expect_pk_mul: bool
):
    """Preprocess each guarded source with only arch macros to verify v_pk_mul_f32 gating."""
    cpp = _find_cpp()
    if cpp is None:
        pytest.skip("No C/C++ preprocessor found on PATH")

    # Strip #include directives so preprocessing runs with zero external headers.
    raw = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    stripped = re.sub(r"^\s*#\s*include\b.*$", "", raw, flags=re.MULTILINE)

    cmd = [cpp, "-E", "-P", "-x", "c++", f"-D{arch_macro}", "-"]
    res = subprocess.run(
        cmd, input=stripped, text=True, capture_output=True, check=False
    )
    assert (
        res.returncode == 0
    ), f"Preprocess failed for {rel_path} ({arch_macro}): {res.stderr}"

    has_asm = "v_pk_mul_f32" in res.stdout
    assert (
        has_asm is expect_pk_mul
    ), f"{rel_path} under {arch_macro}: expected v_pk_mul_f32={expect_pk_mul}, got {has_asm}"


@pytest.mark.parametrize(
    ("arch", "expect_pk_mul"),
    [
        ("gfx906", False),
        ("gfx908", False),
        ("gfx90a", True),
        ("gfx942", True),
        ("gfx950", True),
    ],
)
def test_aiter_opus_plus_pk_mul_f32_hipcc_compile(
    tmp_path: Path, arch: str, expect_pk_mul: bool
):
    """Verify hipcc device-only assembly for aiter::pk_mul_f32 across gfx906/gfx908/gfx90a/gfx942/gfx950 targets."""
    hipcc = _find_hipcc()
    if hipcc is None:
        pytest.skip("hipcc not available")

    src = tmp_path / "check_pk_mul.hip"
    asm_out = tmp_path / f"check_pk_mul_{arch}.s"
    src.write_text(
        '#include "aiter_opus_plus.h"\n'
        "__global__ void check_pk_mul_kernel(float* out, float x0, float x1, float y0, float y1) {\n"
        "    aiter::fp32x2_t a{x0, x1};\n"
        "    aiter::fp32x2_t b{y0, y1};\n"
        "    auto c = aiter::pk_mul_f32(a, b);\n"
        "    out[0] = c[0] + c[1];\n"
        "}\n",
        encoding="utf-8",
    )

    res = subprocess.run(
        [
            hipcc,
            "-S",
            "--cuda-device-only",
            f"--offload-arch={arch}",
            "-O2",
            "-std=c++20",
            f"-I{REPO_ROOT / 'csrc' / 'include'}",
            str(src),
            "-o",
            str(asm_out),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert res.returncode == 0, f"hipcc failed for {arch}:\n{res.stderr}"

    asm_text = asm_out.read_text(encoding="utf-8")
    has_pk_mul = "v_pk_mul_f32" in asm_text
    assert (
        has_pk_mul is expect_pk_mul
    ), f"Expected v_pk_mul_f32={expect_pk_mul} in {arch} assembly, got {has_pk_mul}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
