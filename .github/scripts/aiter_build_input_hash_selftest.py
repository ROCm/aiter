#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Self-test aiter_build_input_hash.py and aiter_codegen_digest.py on small
repositories.

The hash must change with the codegen digest, the build environment and every
tracked file the compiler may read, and stay the same for Python, tuning CSVs,
tests and the scripts that run them, docs and CI configuration. The digest
must change with the generated sources and compile commands only.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "aiter_build_input_hash.py"
DIGEST = SCRIPT.with_name("aiter_codegen_digest.py")

# path -> whether editing it must change the hash
CASES = {
    # Covered by the codegen digest.
    "aiter/__init__.py": False,
    "aiter/fused_moe.py": False,
    "aiter/ops/mha.py": False,
    "aiter/ops/flydsl/__init__.py": False,
    "aiter/configs/tuned_fmoe.csv": False,
    "aiter/configs/model_configs/m_tuned_fmoe.csv": False,
    "aiter/jit/core.py": False,
    "aiter/jit/optCompilerConfig.json": False,
    "csrc/gen/gen_instances.py": False,
    "hsa/codegen.py": False,
    # Tests, docs, CI configuration.
    "op_tests/test_x.py": False,
    "docs/a.md": False,
    "docs/a.png": False,
    "README.md": False,
    "aiter/ops/triton/configs/c.json": False,
    ".github/workflows/w.yaml": False,
    ".github/scripts/aiter_test.sh": False,
    ".github/scripts/split_tests.sh": False,
    ".github/split-test-times/aiter.tsv": False,
    "tests/moe_dispatch/golden/gfx950.jsonl.gz": False,
    # Drives the build.
    "setup.py": True,
    "aiter/jit/utils/cpp_extension.py": True,
    "aiter/jit/utils/jit_cache.py": True,
    # The compiler, or a script of the build, may read these.
    "csrc/kernel.cu": True,
    "csrc/include/a.h": True,
    "csrc/include/table.inc": True,
    "hsa/gfx950/k.co": True,
    "hsa/gfx950/k.s": True,
    "gradlib/g.cpp": True,
    "requirements.txt": True,
    "aiter/new_dir/new.json": True,
    "aiter/ops/flydsl/kernel.h": True,
    "aiter/ops/flydsl/blob.bin": True,
    "tests/run.sh": True,
    "tests/moe_dispatch/other.gz": True,
    ".github/scripts/s.sh": True,
    ".github/scripts/build.py": True,
    ".github/scripts/aiter_test.sh.inc": True,
}

# A prebuild of one module: a generator turns the CSV into a source, dropping
# the rows of other libraries, then Ninja builds it.
SETUP = """
import os, subprocess
from pathlib import Path
from setuptools import setup
from aiter import ops

here = Path(__file__).resolve().parent
module = here / "aiter/jit/build/module_m"
(module / "build/srcs").mkdir(parents=True)
(module / "blob.staging").mkdir()
rows = [r for r in (here / "aiter/configs/t.csv").read_text().split() if "fly" not in r]
(module / "blob.staging/gen.cpp").write_text(f"// {here}\\n" + "\\n".join(rows))
(module / "blob.staging/.token").write_text(str(os.getpid()))
(module / "build/srcs/a.cu").write_text((here / "csrc/a.cu").read_text())
os.environ["AITER_MAX_JOBS"] = str(os.getpid())
os.environ.update(ops.ENV)
(module / "build/build.ninja").write_text(
    f"cuda_cflags = -I{here}/csrc -DARCHS={os.environ['GPU_ARCHS']} {ops.FLAG}\\n"
    "default module_m.so\\n"
)
subprocess.run(["ninja", "-v"], cwd=module / "build", check=True)
assert (module / "build/module_m.so").is_file()
setup(name="not-reached")
"""


CORE = "def build_module(): pass\ndef clone_3rdparty(): pass\n"


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def init(repo: Path) -> None:
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "selftest@example.com")
    git(repo, "config", "user.name", "selftest")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "base")


def script(path: Path, repo: Path, *args: str, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(path), "--repo", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
        **kw,
    )


def write(root: Path, files: dict[str, str]) -> None:
    for path, text in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)


def check_hash(tmp: Path) -> None:
    repo = tmp / "repo"
    write(repo, dict.fromkeys(CASES, "base\n"))
    init(repo)
    env = tmp / "env.json"
    codegen = tmp / "codegen.json"
    env.write_text(json.dumps({"image_id": "sha256:" + "0" * 64}))
    codegen.write_text(json.dumps({"modules": {"module_m": "0"}}))

    def run() -> subprocess.CompletedProcess:
        return script(SCRIPT, repo, "--env", str(env), "--codegen", str(codegen))

    def digest() -> str:
        r = run()
        if r.returncode:
            raise AssertionError(f"hash failed: {r.stderr}")
        return r.stdout.strip()

    for path, changes in CASES.items():
        before = digest()
        (repo / path).write_text("edited\n")
        git(repo, "commit", "-qam", path)
        if (digest() != before) != changes:
            raise AssertionError(
                f"editing {path} {'did not change' if changes else 'changed'} the hash"
            )

    current = digest()
    env.write_text(json.dumps({"image_id": "sha256:" + "1" * 64}))
    if digest() == current:
        raise AssertionError("a different build environment kept the hash")
    current = digest()
    codegen.write_text(json.dumps({"modules": {"module_m": "1"}}))
    if digest() == current:
        raise AssertionError("different generated sources kept the hash")
    codegen.write_text('{"modules": {}}')
    if run().returncode == 0:
        raise AssertionError("an empty codegen digest was accepted")
    codegen.write_text(json.dumps({"modules": {"module_m": "1"}}))

    # The work tree must be the hashed commit, Python included.
    for path in ("csrc/kernel.cu", "aiter/jit/core.py"):
        (repo / path).write_text("modified\n")
        if (
            run().returncode == 0
            or not script(SCRIPT, repo, "--check-worktree").returncode
        ):
            raise AssertionError(f"a modified {path} was not rejected")
        git(repo, "checkout", "--", path)
    for path in ("csrc/new.cu", ".github/scripts/new.sh", "pkg/__init__.py"):
        write(repo, {path: ""})
        if run().returncode == 0:
            raise AssertionError(f"untracked {path} was not rejected")
        (repo / path).unlink()
    write(repo, {".aiter-build-env.json": "{}"})
    if run().returncode or script(SCRIPT, repo, "--check-worktree").returncode:
        raise AssertionError("an untracked CI scratch file was rejected")

    # Paths on the compile command lines must be hashed.
    ninja = "aiter/jit/build/module_m/build/build.ninja"
    if script(SCRIPT, repo, "--check-ninja").returncode == 0:
        raise AssertionError("--check-ninja passed without a build tree")
    # aiter_meta, the copy the build compiles, is gone when this runs.
    for flags, ok in (
        (f"-I{repo}/csrc/include -I{repo}/aiter_meta/csrc -DX=1", True),
        (f"-I{repo}/aiter/jit/build/module_m/blob.staging", True),
        (f"-I{repo}/aiter/ops/flydsl", False),
        (f"-I{repo}/aiter_meta/aiter/ops/flydsl", False),
        (f"-c {repo}/aiter/fused_moe.py", False),
    ):
        write(repo, {ninja: f"cuda_cflags = {flags}\n"})
        r = script(SCRIPT, repo, "--check-ninja")
        if (r.returncode == 0) != ok:
            raise AssertionError(f"--check-ninja on {flags}: {r.stdout}{r.stderr}")


def check_digest(tmp: Path) -> None:
    repo = tmp / "gen"
    write(
        repo,
        {
            "setup.py": SETUP,
            "aiter/__init__.py": "",
            "aiter/ops.py": "FLAG = '-DA'\nENV = {}\n",
            "aiter/jit/core.py": CORE,
            "aiter/configs/t.csv": "ck,1\nfly,1\n",
            "csrc/a.cu": "int a;\n",
        },
    )
    out = tmp / "digest.json"
    # setuptools is not needed, and may be missing, outside the build image.
    stub = tmp / "stub"
    write(stub, {"setuptools/__init__.py": "def setup(**kw): raise SystemExit(3)\n"})
    env = {"PATH": "/usr/bin:/bin", "GPU_ARCHS": "gfx950", "PYTHONPATH": str(stub)}

    def digest() -> str:
        before = sorted(repo.rglob("*"))
        r = script(DIGEST, repo, "--out", str(out), env=env)
        if r.returncode:
            raise AssertionError(f"digest failed: {r.stderr}")
        if sorted(repo.rglob("*")) != before:
            raise AssertionError("the digest changed the checkout")
        return out.read_text()

    base = digest()
    if digest() != base:
        raise AssertionError("two runs gave different digests")
    for path, text, changes in (
        ("aiter/ops.py", "FLAG = '-DA'\nENV = {}\n\ndef new_op(): pass\n", False),
        ("aiter/ops.py", "FLAG = '-DA'\nENV = {'HIPCC_X': '1'}\n", True),
        ("aiter/jit/core.py", CORE + "\ndef get_module(): pass\n", False),
        ("aiter/jit/core.py", CORE.replace("pass", "strip()"), True),
        ("aiter/configs/t.csv", "ck,1\nfly,1\nfly,2\n", False),
        ("aiter/configs/t.csv", "ck,1\nck,2\n", True),
        ("aiter/ops.py", "FLAG = '-DB'\nENV = {}\n", True),
        ("csrc/a.cu", "int b;\n", True),
    ):
        old = (repo / path).read_text()
        write(repo, {path: text})
        if (digest() != base) != changes:
            raise AssertionError(f"{path} = {text!r}: wrong digest")
        write(repo, {path: old})
    env["GPU_ARCHS"] = "gfx942"
    if digest() == base:
        raise AssertionError("other targets kept the digest")
    env["GPU_ARCHS"] = "gfx950"

    # A build in place compares equal, whatever its path, until it differs.
    digest()
    if script(DIGEST, repo, "--check", str(out)).returncode == 0:
        raise AssertionError("--check passed without a build tree")
    bindir = tmp / "bin"
    write(bindir, {"ninja": "#!/bin/sh\n: > module_m.so\n"})
    (bindir / "ninja").chmod(0o755)
    subprocess.run(
        [sys.executable, "setup.py"],
        cwd=repo,
        env={**env, "PATH": f"{bindir}:{env['PATH']}"},
        capture_output=True,
        check=False,
    )
    r = script(DIGEST, repo, "--check", str(out))
    if r.returncode:
        raise AssertionError(f"--check rejected the same build: {r.stderr}")
    write(repo, {"aiter/jit/build/module_m/blob.staging/gen.cpp": "other\n"})
    if script(DIGEST, repo, "--check", str(out)).returncode == 0:
        raise AssertionError("--check accepted different sources")


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        check_hash(Path(tmp).resolve())
        check_digest(Path(tmp).resolve())
    print("aiter_build_input_hash selftest passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
