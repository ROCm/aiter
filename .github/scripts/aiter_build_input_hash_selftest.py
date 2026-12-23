#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Self-test aiter_build_input_hash.py on a small repository.

The hash must change with every tracked file outside EXCLUDED, with C/C++
sources and with modules the prebuild imports anywhere, and stay the same for
the excluded code (FlyDSL/Triton Python, tests and the scripts that run them,
docs, CI configuration).
--check-reads must reject a read of a tracked file that is not hashed.
"""

from __future__ import annotations

import json
import os
import shutil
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
    "csrc/gen/helper.py": "from aiter.utility.genhelp import g\nimport aiter.ops.triton.used\n",
    "aiter/ops/triton/__init__.py": "",
    "aiter/ops/triton/used.py": "u = 1\n",
    "aiter/ops/triton/other.py": "t = 1\n",
    "aiter/ops/flydsl/kernel.h": "int h;\n",
    "aiter/ops/flydsl/blob.bin": "b\n",
    "aiter/ops/triton/configs/c.json": "{}\n",
    "tests/run.sh": "",
    "aiter/moev2/m.py": "",
    "aiter/new_dir/new.py": "",
    ".github/workflows/w.yaml": "",
    ".github/scripts/s.sh": "",
    ".github/scripts/aiter_test.sh": "",
    ".github/scripts/split_tests.sh": "",
    ".github/scripts/aiter_test.sh.inc": "",
    ".github/split-test-times/aiter.tsv": "",
    "tests/moe_dispatch/golden/gfx950.jsonl.gz": "",
    "tests/moe_dispatch/other.gz": "",
    "README.md": "",
    "csrc/tune/tune.py": "from aiter.utility.tuner import t\n",
    "aiter/ops/moe_nvfp4_common.py": "c = 1\n",
    "aiter/ops/moe_nvfp4_dispatch.py": "from .moe_nvfp4_common import c\n",
    "aiter/ops/other_op.py": "o = 1\n\ndef f():\n    from aiter.ops.flydsl import lazy\n",
    "aiter/ops/flydsl/lazy.py": "",
    "aiter/aot/flydsl/other.py": "",
    "hsa/codegen.py": "",
    "op_tests/test_x.py": "",
    "tests/test_y.py": "",
    "docs/a.md": "",
}

# path -> whether editing it must change the hash
CASES = {
    "aiter/ops/flydsl/lazy.py": False,
    "aiter/aot/flydsl/other.py": False,
    "aiter/ops/triton/other.py": False,
    "aiter/moev2/m.py": False,
    "op_tests/test_x.py": False,
    "tests/test_y.py": False,
    "docs/a.md": False,
    ".github/workflows/w.yaml": False,
    "README.md": False,
    "aiter/ops/triton/configs/c.json": False,
    "aiter/ops/flydsl/blob.bin": True,
    "tests/run.sh": True,
    "aiter/ops/triton/used.py": True,
    "aiter/ops/flydsl/fly.py": True,
    "aiter/aot/flydsl/common.py": True,
    "aiter/ops/flydsl/kernel.h": True,
    "aiter/ops/other_op.py": True,
    "aiter/utility/tuner.py": True,
    "aiter/new_dir/new.py": True,
    ".github/scripts/s.sh": True,
    ".github/scripts/aiter_test.sh": False,
    ".github/scripts/split_tests.sh": False,
    ".github/scripts/aiter_test.sh.inc": True,
    ".github/split-test-times/aiter.tsv": False,
    "tests/moe_dispatch/golden/gfx950.jsonl.gz": False,
    "tests/moe_dispatch/other.gz": True,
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


def check_reads(repo: Path, tmp: Path) -> None:
    logs = tmp / "reads"

    def check(*paths: str, err: bool = False) -> int:
        # "D:<dir>" is a listed directory, anything else a read file.
        shutil.rmtree(logs, ignore_errors=True)
        logs.mkdir()
        (logs / "1.log").write_text(
            "".join(
                f"D {repo / p[2:]}\n" if p.startswith("D:") else f"F {repo / p}\n"
                for p in paths
            )
        )
        if err:
            (logs / "2.err").write_text("open 'x': OSError()\n")
        return subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--repo",
                str(repo),
                "--check-reads",
                str(logs),
            ],
            capture_output=True,
            text=True,
            check=False,
        ).returncode

    expected = ("aiter/jit/core.py", "aiter/jit/optCompilerConfig.json")
    if (
        check(*expected, "csrc/kernel.cu", "aiter/ops/triton/used.py", "/etc/hostname")
        != 0
    ):
        raise AssertionError("reads of hashed files were rejected")
    ok = (
        "csrc/kernel.cu",
        "aiter/ops/triton/used.py",
        "aiter/ops/triton/__pycache__/used.cpython-312.pyc",
        "aiter/jit/build/generated.cpp",
        "D:csrc",
        "D:aiter/ops",
    )
    if check(*expected, *ok) != 0:
        raise AssertionError("reads of hashed or generated files were rejected")
    for bad in (
        "aiter/ops/triton/other.py",
        "aiter/ops/triton/__pycache__/other.cpython-312.pyc",
        "aiter/ops/triton/missing.py",
        "D:aiter/ops/triton",
        "D:aiter/ops/triton/configs",
        ".github/scripts/aiter_test.sh",
        "D:tests/moe_dispatch/golden",
    ):
        if check(*expected, bad) == 0:
            raise AssertionError(f"a read of excluded {bad} was not rejected")
    if check("csrc/kernel.cu") == 0:
        raise AssertionError("an incomplete read log was not rejected")
    if check(*expected, err=True) == 0:
        raise AssertionError("a read the audit could not log was not rejected")
    if check(*expected, "aiter_meta/csrc/kernel.cu", "D:aiter_meta/csrc") != 0:
        raise AssertionError("a read of the aiter_meta copy of csrc was rejected")

    # Paths on the ninja compile lines count as reads.
    ninja = repo / "aiter/jit/build/module_m/build/build.ninja"
    ninja.parent.mkdir(parents=True)
    ninja.write_text(f"cuda_cflags = -I{repo}/aiter_meta/csrc -DX=1\n")
    if check(*expected) != 0:
        raise AssertionError("a hashed include directory in build.ninja was rejected")
    ninja.write_text(f"cuda_cflags = -I{repo}/aiter/ops/triton\n")
    if check(*expected) == 0:
        raise AssertionError(
            "an excluded include directory in build.ninja was not rejected"
        )
    shutil.rmtree(repo / "aiter/jit/build")

    # The audit itself, loaded through a .pth file as aiter_wheel_build.sh
    # does: imports, reads from threads, listed directories and a child
    # process with an empty environment are logged; writes are not; a Python
    # child without site is an error.
    shutil.rmtree(logs, ignore_errors=True)
    logs.mkdir()
    site_dir = tmp / "site"
    site_dir.mkdir(exist_ok=True)
    (site_dir / "aiter_build_read_audit.pth").write_text(
        f"import sys; sys.path.append({str(SCRIPT.parent)!r}); import"
        f" aiter_build_read_audit as a; a.start({str(logs)!r}, {str(repo)!r})\n"
    )
    load = f"import site; site.addsitedir({str(site_dir)!r})"
    child = f"{load}; open({str(repo / 'hsa/codegen.py')!r}).read()"
    code = (
        f"{load}\n"
        "import os, sys, threading, subprocess\n"
        f"sys.path.insert(0, {str(repo)!r})\n"
        "import aiter.ops.enum\n"
        f"t = threading.Thread(target=lambda: open({str(repo / 'csrc/kernel.cu')!r}).read())\n"
        "t.start(); t.join()\n"
        f"os.listdir({str(repo / 'aiter/ops/triton')!r})\n"
        f"open({str(repo / 'tests/written.txt')!r}, 'w').close()\n"
        f"subprocess.run([sys.executable, '-c', {child!r}], env={{}}, check=True)\n"
        "subprocess.run([sys.executable, '-S', '-c', 'pass'], check=True)\n"
        "subprocess.run(['true', '-Iaiter/ops/flydsl', 'aiter/ops/triton/other.py'],"
        f" cwd={str(repo)!r}, check=True)\n"
        f"os.system('true {repo}/tests/test_y.py')\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("AITER_CI_READ")}
    subprocess.run([sys.executable, "-c", code], env=env, check=True, cwd=tmp)
    got = set()
    for log in logs.glob("*.log"):
        for line in log.read_text().splitlines():
            kind, _, path = line.partition(" ")
            rel = Path(path).resolve().relative_to(repo.resolve()).as_posix()
            got.add(f"{kind} {rel}")
    for want in (
        "F aiter/ops/enum.py",
        "F aiter/__init__.py",
        "F csrc/kernel.cu",
        "F hsa/codegen.py",
        "D aiter/ops/triton",
        "D aiter/ops/flydsl",
        "F aiter/ops/triton/other.py",
        "F tests/test_y.py",
    ):
        if want not in got:
            raise AssertionError(f"the audit did not log {want}: {sorted(got)}")
    if "F tests/written.txt" in got:
        raise AssertionError("the audit logged a write")
    errs = "".join(e.read_text() for e in logs.glob("*.err"))
    if "without site" not in errs:
        raise AssertionError(f"a Python child without site was not reported: {errs!r}")
    (repo / "tests/written.txt").unlink()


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
        for path in (".github/scripts/new.sh", "pkg/__init__.py", "tests/scratch.py"):
            (repo / path).parent.mkdir(parents=True, exist_ok=True)
            (repo / path).write_text("")
            if run(repo, env).returncode == 0:
                raise AssertionError(f"untracked {path} was not rejected")
            (repo / path).unlink()
        (repo / ".aiter-build-env.json").write_text("{}")
        if run(repo, env).returncode != 0:
            raise AssertionError("an untracked CI scratch file was rejected")
        worktree = [
            sys.executable,
            str(SCRIPT),
            "--repo",
            str(repo),
            "--check-worktree",
        ]
        if subprocess.run(worktree, capture_output=True, check=False).returncode != 0:
            raise AssertionError("--check-worktree rejected a clean tree")
        (repo / "aiter/jit/core.py").write_text("patched = 1\n")
        if subprocess.run(worktree, capture_output=True, check=False).returncode == 0:
            raise AssertionError("--check-worktree accepted a modified input")
        git(repo, "checkout", "--", "aiter/jit/core.py")
        check_reads(repo, Path(tmp))
    print("aiter_build_input_hash selftest passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
