# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only test: the CK Tile MoE instances do not depend on GPU_ARCHS order."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

_GENERATOR = (
    Path(__file__).resolve().parents[1]
    / "csrc/ck_tile_gemm_moe_2stages/gen_instances.py"
)


def _generate(tmp_path, archs):
    out = tmp_path / archs.replace(";", "_")
    out.mkdir()
    subprocess.run(
        [sys.executable, str(_GENERATOR), "--working_path", str(out)],
        env={**os.environ, "GPU_ARCHS": archs},
        check=True,
        capture_output=True,
        text=True,
    )
    return {
        str(path.relative_to(out)): path.read_text().replace(str(out), "")
        for path in out.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize(
    "archs",
    [
        "gfx950",
        "gfx950;gfx942",
        "gfx942;gfx950;gfx1250",
        "gfx1250;gfx950;gfx942",
    ],
)
def test_builds_with_gfx950_generate_the_same_instances(tmp_path, archs):
    expected = _generate(tmp_path, "gfx942;gfx950")

    assert any("afp8" in name for name in expected)
    assert _generate(tmp_path, archs) == expected


def test_no_instances_without_gfx950(tmp_path):
    files = _generate(tmp_path, "gfx942;gfx1250")

    assert not [name for name in files if name.startswith("instances")]


def test_fp8_instances_compile_only_for_gfx950(tmp_path):
    # CK has a static assert for this; gfx1250 must not see them.
    files = _generate(tmp_path, "gfx942;gfx950;gfx1250")

    fp8 = [text for name, text in files.items() if "_afp8_" in name]
    assert len(fp8) == 48
    for text in fp8:
        assert text.startswith(
            "#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx950__)\n"
        )
