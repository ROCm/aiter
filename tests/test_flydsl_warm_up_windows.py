# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Windows has no os.fork, os.register_at_fork or fcntl. FlyDSL has no Windows
wheel. aiter must import there. The FlyDSL call warm-up must stay off there."""

import pathlib
import subprocess
import sys

_REPO = pathlib.Path(__file__).resolve().parents[1]

# torch selects its fork hook from sys.platform. Import it before the del.
_CODE = """
import os, sys, torch
del os.fork, os.register_at_fork
import aiter
from aiter.aot.flydsl import call_warm_up
sys.modules["fcntl"] = sys.modules["flydsl"] = None
assert call_warm_up._activate() is False
"""


def test_aiter_without_fork_fcntl_or_flydsl():
    result = subprocess.run(
        [sys.executable, "-c", _CODE],
        cwd=_REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]
