# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Exercise the public native Triton MHA entry point on a HIP runner."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from aiter.ops.triton.utils.config_utils import resolve_config_dir


@pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires a HIP GPU"
)
def test_mha_triton_jit(tmp_path):
    device = torch.cuda.current_device()
    arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
    directory = resolve_config_dir(
        "attention", "MHA", backend="triton", arch=arch, cu_num=None
    )
    if not (Path(directory) / "DEFAULT.json").is_file():
        pytest.skip(f"No Triton MHA table for {arch}")

    script = Path(__file__).resolve().parents[2] / "cpp/mha_triton_jit/smoke_test.sh"
    env = dict(os.environ, AITER_WHISPER_PYTHON=sys.executable, TMPDIR=str(tmp_path))
    subprocess.run(["bash", str(script)], env=env, check=True, timeout=300)
