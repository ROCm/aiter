# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import os
import subprocess
import sys

import pytest

_CODE = """
import aiter, torch
print(torch.cuda.is_initialized())
props = map(torch.cuda.get_device_properties, range(torch.cuda.device_count()))
print(",".join({p.gcnArchName.split(":")[0] for p in props}))
"""


@pytest.mark.skipif(
    bool(
        os.environ.get("TRITON_OVERRIDE_ARCH")
        or os.environ.get("HSA_OVERRIDE_GFX_VERSION")
    ),
    reason="arch override is set",
)
def test_import_keeps_hip_uninitialized():
    # import aiter must leave HIP uninitialized, so the process can still fork.
    out = subprocess.run(
        [sys.executable, "-c", _CODE],
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    ).stdout
    initialized, archs = out.strip().splitlines()[-2:]
    if "," in archs or archs in ("", "gfx1250"):
        pytest.skip(f"the Triton driver probe is used for archs {archs!r}")
    assert initialized == "False"
