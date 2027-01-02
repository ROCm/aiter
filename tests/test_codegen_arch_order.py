# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only tests: generated kernels do not depend on the GPU_ARCHS order."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("pandas")

_CSRC = Path(__file__).resolve().parents[1] / "csrc"
_MOE_CKTILE = "ck_tile_gemm_moe_2stages/gen_instances.py --working_path {}"
_CK_MOE = (
    "ck_gemm_moe_2stages_codegen/gen_instances.py "
    "-a {0} -b {0} -c b16 -q {1} -act {2} -m 2 -w {{}}"
)
_GENERATORS = {
    "moe_cktile": _MOE_CKTILE,
    "moe_ck_a16w16": _CK_MOE.format("b16", "no", "gelu"),
    "moe_ck_a8w8": _CK_MOE.format("f8", "per_token", "silu"),
    "a8w8_blockscale": (
        "ck_gemm_a8w8_blockscale/gen_instances_cktile.py "
        "--working_path {} --tune_file no_tuned_rows.csv"
    ),
    "a8w8_bpreshuffle": (
        "cktile_gemm_a8w8_bpreshuffle/gen_instances.py "
        "--working_path {} --tune_file no_tuned_rows.csv"
    ),
}


def _generate(tmp_path, command, archs):
    out = tmp_path / archs.replace(";", "_")
    out.mkdir()
    subprocess.run(
        [sys.executable, *command.format(out).split()],
        cwd=_CSRC,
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


@pytest.mark.parametrize("generator", _GENERATORS)
def test_kernels_do_not_depend_on_arch_order(tmp_path, generator):
    command = _GENERATORS[generator]
    expected = _generate(tmp_path, command, "gfx942;gfx950")

    assert expected
    assert _generate(tmp_path, command, "gfx950;gfx942") == expected
    with_gfx1250 = _generate(tmp_path, command, "gfx942;gfx950;gfx1250")
    assert _generate(tmp_path, command, "gfx1250;gfx950;gfx942") == with_gfx1250
    if generator.startswith("moe_ck_"):
        # gfx1250 shares gfx942's table, so ck2stages only adds its name to
        # that table's dispatch branch, instance guards and lookup arch lists.
        name = r' \|\| defined\(__gfx1250__\)|gfx == "gfx1250" \|\| |"gfx1250", '
        with_gfx1250 = {k: re.sub(name, "", v) for k, v in with_gfx1250.items()}
    assert with_gfx1250 == expected


@pytest.mark.parametrize("generator", _GENERATORS)
@pytest.mark.parametrize("other", ["gfx90a", "gfx1250"])
def test_order_does_not_matter_without_gfx950(tmp_path, generator, other):
    command = _GENERATORS[generator]
    expected = _generate(tmp_path, command, f"gfx942;{other}")

    assert expected
    assert _generate(tmp_path, command, f"{other};gfx942") == expected


def test_moe_cktile_has_no_instances_without_gfx950(tmp_path):
    files = _generate(tmp_path, _MOE_CKTILE, "gfx942;gfx1250")

    assert not [name for name in files if name.startswith("instances")]


def test_moe_cktile_compiles_fp8_instances_only_for_gfx950(tmp_path):
    # CK has a static assert for this; gfx1250 must not see them.
    files = _generate(tmp_path, _MOE_CKTILE, "gfx942;gfx950;gfx1250")

    fp8 = [text for name, text in files.items() if "_afp8_" in name]
    assert len(fp8) == 48
    for text in fp8:
        assert text.startswith(
            "#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx950__)\n"
        )


def test_blockscale_compiles_8_warp_instances_only_for_gfx9(tmp_path):
    # CK has a static assert against them on wave32 archs such as gfx1250.
    command = _GENERATORS["a8w8_blockscale"]
    files = _generate(tmp_path, command, "gfx942;gfx950;gfx1250")

    instances = {n: text for n, text in files.items() if n.startswith("instances")}
    guarded = {n for n, text in instances.items() if "defined(__GFX9__)" in text}
    assert guarded
    assert guarded == {name for name in instances if "_4x2x1_" in name}
