# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only tests for the modules a prebuild leaves out for its GPU_ARCHS."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

GFX9_ONLY = "module_moe_sorting_opus"
NOT_STRICT = "module_pa_mqa_logits_mxfp4_opus"
CK = "module_gemm_a8w8"
CK_VARIANT = "mha_varlen_fwd_bf16_nlogits_nbias_mask_lse_ndropout_nskip_nqscale"

# As in setup.py: import jit without the GPU-dependent aiter ops. A new process
# does not see the aiter stub of conftest.py.
_SCRIPT = """
import json, sys
from jit.utils import prebuild
print(json.dumps([
    prebuild._exclude_ops(1, enable_ck, sys.argv[1] == "all_archs")
    for enable_ck in (0, 1)
]))
"""


def _left_out(archs, mode="for_gpu_archs"):
    """Which modules are left out, without and with CK."""
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT, mode],
        cwd=Path(__file__).resolve().parents[1] / "aiter",
        env={**os.environ, "GPU_ARCHS": archs},
        check=True,
        capture_output=True,
        text=True,
    )
    no_ck, with_ck = json.loads(result.stdout.splitlines()[-1])
    # A gfx1250 build leaves out CK modules and their variants together.
    assert (CK in with_ck) == (CK_VARIANT in with_ck)
    return (
        GFX9_ONLY in no_ck,
        GFX9_ONLY in with_ck,
        NOT_STRICT in with_ck,
        CK in with_ck,
    )


@pytest.mark.parametrize(
    ("archs", "expected"),
    [
        ("gfx1250", (True, True, False, True)),
        ("gfx1250-strict", (True, True, True, True)),
        ("gfx1250;gfx1250-strict", (True, True, True, True)),
        ("gfx942;gfx950;gfx1250", (False, False, False, False)),
        ("gfx942", (False, False, False, False)),
    ],
)
def test_only_gfx1250_builds_leave_modules_out(archs, expected):
    assert _left_out(archs) == expected


def test_one_module_build_is_not_filtered():
    # The arch fallback tries a module for gfx1250 alone and needs its real result.
    assert _left_out("gfx1250", "all_archs") == (False,) * 4
