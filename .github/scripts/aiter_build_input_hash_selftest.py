#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Self-test aiter_build_input_hash.py on a small repository.

The hash must change with every input of the compiled modules and stay the
same for code they do not depend on (FlyDSL Python, tests, docs).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "aiter_build_input_hash.py"

FILES = {
    "setup.py": "import aiter_worker_limits\nfrom aiter.aot.flydsl.common import run_aot\n",
    "aiter_worker_limits.py": "",
    "requirements.txt": "pandas\n",
    "aiter/__init__.py": "from .ops.flydsl import fly\n",
    "aiter/test_common.py": "from aiter.ops.enum import E\n",
    "aiter/ops/__init__.py": "",
    "aiter/ops/enum.py": "E = 1\n",
    "aiter/ops/flydsl/__init__.py": "",
    "aiter/ops/flydsl/fly.py": "x = 1\n",
    "aiter/aot/__init__.py": "",
    "aiter/aot/flydsl/__init__.py": "",
    "aiter/aot/flydsl/common.py": "def run_aot(): pass\n",
    "aiter/utility/__init__.py": "",
    "aiter/utility/dtypes.py": "d = 1\n",
    "aiter/utility/genhelp.py": "g = 1\n",
    "aiter/utility/tuner.py": "from aiter.ops.flydsl import fly\n",
    "aiter/configs/tuned.csv": "a,b\n",
    "aiter/jit/__init__.py": "",
    "aiter/jit/core.py": "from ..test_common import x\nfrom aiter.utility.dtypes import d\n",
    "aiter/jit/utils/chip_info.py": "",
    "aiter/jit/optCompilerConfig.json": json.dumps(
        {"m": {"blob_gen_cmd": ["{AITER_CSRC_DIR}/gen/gen_instances.py --w {}"]}}
    ),
    "csrc/kernel.cu": "int k;\n",
    "csrc/gen/gen_instances.py": "from chip_info import x\nfrom helper import h\n",
    "csrc/gen/helper.py": "from aiter.utility.genhelp import g\n",
    "csrc/tune/tune.py": "from aiter.utility.tuner import t\n",
    "aiter/ops/moe_nvfp4_common.py": "c = 1\n",
    "aiter/ops/moe_nvfp4_dispatch.py": "from .moe_nvfp4_common import c\n",
    "aiter/ops/other_op.py": "o = 1\n",
    "hsa/codegen.py": "",
    "op_tests/test_x.py": "",
    "tests/test_y.py": "",
    "docs/a.md": "",
}

# path -> whether editing it must change the hash
CASES = {
    "aiter/ops/flydsl/fly.py": False,
    "aiter/aot/flydsl/common.py": False,
    "aiter/utility/tuner.py": False,
    "op_tests/test_x.py": False,
    "tests/test_y.py": False,
    "docs/a.md": False,
    "aiter/ops/other_op.py": False,
    "csrc/kernel.cu": True,
    "aiter/ops/moe_nvfp4_common.py": True,
    "aiter/ops/moe_nvfp4_dispatch.py": True,
    "csrc/tune/tune.py": True,
    "csrc/gen/helper.py": True,
    "aiter/utility/genhelp.py": True,
    "aiter/utility/dtypes.py": True,
    "aiter/test_common.py": True,
    "aiter/ops/enum.py": True,
    "aiter/__init__.py": True,
    "aiter/configs/tuned.csv": True,
    "aiter/jit/core.py": True,
    "requirements.txt": True,
    "setup.py": True,
    "hsa/codegen.py": True,
}


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def run(repo: Path, env: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--repo", str(repo), "--env", str(env)],
        capture_output=True,
        text=True,
        check=False,
    )


def digest(repo: Path, env: Path) -> str:
    r = run(repo, env)
    if r.returncode:
        raise AssertionError(f"hash failed: {r.stderr}")
    return r.stdout.strip()


def commit(repo: Path, path: str, text: str) -> None:
    (repo / path).write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", path)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "repo"
        for path, text in FILES.items():
            (repo / path).parent.mkdir(parents=True, exist_ok=True)
            (repo / path).write_text(text)
        git(repo, "init", "-q")
        git(repo, "config", "user.email", "selftest@example.com")
        git(repo, "config", "user.name", "selftest")
        git(repo, "add", "-A")
        git(repo, "commit", "-qm", "base")
        env = Path(tmp) / "env.json"
        env.write_text(json.dumps({"image_id": "sha256:" + "0" * 64}))

        base = digest(repo, env)
        for path, changes in CASES.items():
            before = digest(repo, env)
            commit(repo, path, FILES[path] + "\n# edited\n")
            after = digest(repo, env)
            if (after != before) != changes:
                raise AssertionError(
                    f"editing {path} {'did not change' if changes else 'changed'} the hash"
                )
        if digest(repo, env) == base:
            raise AssertionError("the hash did not change at all")

        current = digest(repo, env)
        env.write_text(json.dumps({"image_id": "sha256:" + "1" * 64}))
        if digest(repo, env) == current:
            raise AssertionError("a different build environment kept the hash")

        (repo / "csrc/kernel.cu").write_text("int changed;\n")
        if run(repo, env).returncode == 0:
            raise AssertionError("a modified input was not rejected")
        git(repo, "checkout", "--", "csrc/kernel.cu")
        (repo / "csrc/new.cu").write_text("int n;\n")
        if run(repo, env).returncode == 0:
            raise AssertionError("an untracked input was not rejected")
        (repo / "csrc/new.cu").unlink()
        (repo / "tests/scratch.py").write_text("")
        if run(repo, env).returncode != 0:
            raise AssertionError("an untracked non-input was rejected")
    print("aiter_build_input_hash selftest passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
