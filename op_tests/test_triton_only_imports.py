# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import os
import subprocess
import sys
from pathlib import Path


def test_triton_only_imports_preserve_caller_hipify(tmp_path):
    root = Path(__file__).resolve().parents[1]
    (tmp_path / "hipify.py").write_text("caller_package = True\n", encoding="utf-8")
    env = dict(os.environ, AITER_TRITON_ONLY="1", PYTHONPATH=str(root))
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from pathlib import Path
import aiter.ops.triton.quant
import aiter.ops.triton.attention.fav3_sage
import hipify

assert aiter.ops.triton.quant.__path__
assert hipify.caller_package
assert "aiter.jit.utils.cpp_extension" not in sys.modules
assert "cpp_extension" not in sys.modules
utils = Path(aiter.__file__).resolve().parent / "jit" / "utils"
assert utils not in [Path(p).resolve() for p in sys.path]
""",
        ],
        cwd=tmp_path,
        env=env,
        check=True,
    )
