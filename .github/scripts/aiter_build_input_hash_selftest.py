#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Check real repository paths and exercise both codegen targets in small repos."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import aiter_build_input_hash as inputs
import aiter_reuse_main_wheel as reuse
from aiter_codegen_digest import without_root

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
    ".github/aiter-test-selection/p0.list": False,
    ".github/scripts/aiter_test.sh": False,
    ".github/scripts/select_aiter_tests.py": False,
    ".github/scripts/split_tests.sh": False,
    ".github/split-test-times/aiter.tsv": False,
    "tests/moe_dispatch/golden/gfx950.jsonl.gz": False,
    # Drives the build.
    "setup.py": True,
    "aiter/jit/core.py": True,
    "aiter/jit/utils/new/helper.py": True,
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
(module / "build/include").mkdir()
(module / "build/include/gen.h").write_text("header")
os.environ["INCLUDE_PATH"] = str(here / "csrc")
rows = [r for r in (here / "aiter/configs/t.csv").read_text().split() if "fly" not in r]
(module / "blob.staging/gen.cpp").write_text(f"// {here}\\n" + "\\n".join(rows))
(module / "blob.staging/.token").write_text(str(os.getpid()))
(module / "build/srcs/a.cu").write_text((here / "csrc/a.cu").read_text())
os.environ["AITER_MAX_JOBS"] = str(os.getpid())
os.environ.update(ops.ENV)
if os.environ["GPU_ARCHS"] == "gfx950":
    (module / "blob.staging/single.cpp").write_text("single")
(module / "build/build.ninja").write_text(
    f"cuda_cflags = -I{here}/csrc -DARCHS={os.environ['GPU_ARCHS']} {ops.FLAG}\\n"
    "default module_m.so\\n"
)
subprocess.run(["ninja", "-v"], cwd=module / "build", check=True)
assert (module / "build/module_m.so").is_file()
setup(name="not-reached")
"""


SINGLE = "gfx950"
DUAL = "gfx942;gfx950"


def check_checkout() -> None:
    repo = SCRIPT.parents[2]
    entries = inputs.tracked(repo, "HEAD")
    paths = set(inputs.input_paths(entries))
    for path in inputs.TEST_ONLY:
        matches = {p for p in entries if inputs.under(p, path)}
        if not matches or matches & paths:
            raise AssertionError(f"Stale or ineffective TEST_ONLY entry: {path}")
    for path in entries:
        if (
            path.startswith("aiter/jit/utils/")
            and path.endswith(".py")
            and path not in paths
        ):
            raise AssertionError(f"Unhashed build helper: {path}")
    core = "aiter/jit/core.py"
    functions = {
        n.name
        for n in ast.parse((repo / core).read_text()).body
        if isinstance(n, ast.FunctionDef)
    }
    if core not in paths or not {"build_module", "clone_3rdparty"} <= functions:
        raise AssertionError("Review the build drivers covered by the hash")
    # Files of CODEGEN_SUFFIXES are not hashed, so no source may include one.
    suffixes = "|".join(re.escape(s) for s in sorted(inputs.CODEGEN_SUFFIXES))
    pattern = rf"(#[[:space:]]*(include|embed)|\.(incbin|include)).*({suffixes})[\">]"
    r = subprocess.run(
        ["git", "-C", str(repo), "grep", "-nE", pattern, "HEAD", "--"]
        + ["csrc", "hsa", "gradlib", "3rdparty/ck_helper"],
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode != 1:
        raise AssertionError(f"Sources include unhashed files: {r.stdout}{r.stderr}")
    workflow = (repo / ".github/workflows/aiter-test.yaml").read_text()
    arch_line = next(
        line for line in workflow.splitlines() if line.startswith("  GPU_ARCH_LIST:")
    )
    if not arch_line.endswith("&& 'gfx942;gfx950' || 'gfx950' }}"):
        raise AssertionError("Check codegen targets against GPU_ARCH_LIST")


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
    results = {
        a: {"modules": {"module_m": "0"}, "environment": "env"} for a in (SINGLE, DUAL)
    }
    codegen.write_text(json.dumps(results))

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
    for archs in (SINGLE, DUAL):
        current = digest()
        results[archs]["modules"]["module_m"] = "1"
        codegen.write_text(json.dumps(results))
        if digest() == current:
            raise AssertionError(
                f"Different generated sources for {archs} kept the hash"
            )
        for invalid in (
            {},
            {"modules": {}, "environment": "env"},
            {"modules": {"m": "1"}},
        ):
            codegen.write_text(json.dumps({**results, archs: invalid}))
            if run().returncode == 0:
                raise AssertionError(f"Incomplete result for {archs} accepted")
        codegen.write_text(json.dumps({archs: results[archs]}))
        if run().returncode == 0:
            raise AssertionError("A single target list was accepted")
        codegen.write_text(json.dumps(results))

    for path in (
        "setup.py",
        "aiter/jit/core.py",
        "aiter/jit/utils/cpp_extension.py",
        "aiter/jit/utils/jit_cache.py",
    ):
        git(repo, "mv", path, path + ".moved")
        git(repo, "commit", "-qm", "rename driver")
        r = run()
        if not r.returncode or path not in r.stderr:
            raise AssertionError(f"Missing driver {path} was not diagnosed")
        git(repo, "mv", path + ".moved", path)
        git(repo, "commit", "-qm", "restore driver")

    # The work tree must be the hashed commit, Python included.
    for path in ("csrc/kernel.cu", "aiter/jit/core.py", "aiter/fused_moe.py"):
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
            "aiter/configs/t.csv": "ck,1\nfly,1\n",
            "csrc/a.cu": "int a;\n",
        },
    )
    out = tmp / "digest.json"
    # setuptools is not needed, and may be missing, outside the build image.
    stub = tmp / "stub"
    write(stub, {"setuptools/__init__.py": "def setup(**kw): pass\n"})
    env = {"PATH": "/usr/bin:/bin", "GPU_ARCHS": "gfx950", "PYTHONPATH": str(stub)}

    def digest() -> str:
        before = sorted(repo.rglob("*"))
        r = script(DIGEST, repo, "--out", str(out), env=env)
        if r.returncode:
            raise AssertionError(f"digest failed: {r.stderr}")
        if sorted(repo.rglob("*")) != before:
            raise AssertionError("the digest changed the checkout")
        return out.read_text()

    text = b'-I/workspace/a "/workspace" X=/workspace: out/workspace /workspace2 /workspace.d'
    want = b'-I@REPO@/a "@REPO@" X=@REPO@: out/workspace /workspace2 /workspace.d'
    if without_root(text, "/workspace") != want:
        raise AssertionError("Text that is not the checkout path was replaced")
    sccache = (
        b"nvcc = /workspace/.aiter-sccache/bin/v0.23.0/x86_64-unknown-linux-musl/"
        b"sccache /opt/rocm/bin/amdclang++\n"
        b"cuda_cflags = -x hip --rocm-path=/opt/rocm -I/workspace/csrc -DARCHS=gfx950\n"
    )
    canonical = (
        b"nvcc = /opt/rocm/bin/hipcc\n" b"cuda_cflags = -I@REPO@/csrc -DARCHS=gfx950\n"
    )
    if without_root(sccache, "/workspace") != canonical:
        raise AssertionError("sccache ROCm clang flags were not canonicalized")
    old_home = os.environ.get("ROCM_HOME")
    old_path = os.environ.get("ROCM_PATH")
    try:
        os.environ["ROCM_HOME"] = "/opt/rocm-home"
        os.environ["ROCM_PATH"] = "/opt/rocm-path"
        sccache = (
            b"nvcc = /workspace/.aiter-sccache/bin/v0.23.0/x86_64-unknown-linux-musl/"
            b"sccache /opt/rocm-home/llvm/bin/clang++\n"
            b"cuda_cflags = -x hip --rocm-path=/opt/rocm-home -I/workspace/csrc\n"
        )
        canonical = (
            b"nvcc = /opt/rocm-home/bin/hipcc\n" b"cuda_cflags = -I@REPO@/csrc\n"
        )
        if without_root(sccache, "/workspace") != canonical:
            raise AssertionError("ROCM_HOME sccache flags were not canonicalized")
    finally:
        if old_home is None:
            os.environ.pop("ROCM_HOME", None)
        else:
            os.environ["ROCM_HOME"] = old_home
        if old_path is None:
            os.environ.pop("ROCM_PATH", None)
        else:
            os.environ["ROCM_PATH"] = old_path
    old_path_env = os.environ.get("PATH", "")
    old_home = os.environ.get("ROCM_HOME")
    old_path = os.environ.get("ROCM_PATH")
    try:
        discovered = tmp / "discovered-rocm"
        write(discovered, {"bin/hipcc": ""})
        (discovered / "bin/hipcc").chmod(0o755)
        os.environ.pop("ROCM_HOME", None)
        os.environ.pop("ROCM_PATH", None)
        os.environ["PATH"] = f"{discovered / 'bin'}{os.pathsep}{old_path_env}"
        sccache = (
            b"nvcc = /workspace/.aiter-sccache/bin/v0.23.0/x86_64-unknown-linux-musl/"
            + os.fsencode(f"sccache {discovered}/llvm/bin/clang++\n")
            + os.fsencode(
                f"cuda_cflags = -x hip --rocm-path={discovered} -I/workspace/csrc\n"
            )
        )
        canonical = (
            os.fsencode(f"nvcc = {discovered}/bin/hipcc\n")
            + b"cuda_cflags = -I@REPO@/csrc\n"
        )
        if without_root(sccache, "/workspace") != canonical:
            raise AssertionError("discovered ROCm sccache flags were not canonicalized")
    finally:
        os.environ["PATH"] = old_path_env
        if old_home is None:
            os.environ.pop("ROCM_HOME", None)
        else:
            os.environ["ROCM_HOME"] = old_home
        if old_path is None:
            os.environ.pop("ROCM_PATH", None)
        else:
            os.environ["ROCM_PATH"] = old_path
    base = digest()
    if digest() != base:
        raise AssertionError("two runs gave different digests")
    env["GPU_ARCHS"] = DUAL
    if digest() != base:
        raise AssertionError("Main and PR computed different target sets")
    original = json.loads(base)
    write(
        repo,
        {"setup.py": SETUP.replace('write_text("single")', 'write_text("changed")')},
    )
    changed = json.loads(digest())
    if changed[DUAL] != original[DUAL] or changed[SINGLE] == original[SINGLE]:
        raise AssertionError("A single-target change must affect only gfx950")
    write(
        repo,
        {
            "setup.py": SETUP
            + "\nif os.environ['GPU_ARCHS'] == 'gfx950': raise SystemExit(2)\n"
        },
    )
    r = script(DIGEST, repo, "--out", str(out), env=env)
    if not r.returncode or f"{SINGLE} exited with 2" not in r.stderr.splitlines()[-1]:
        raise AssertionError(f"Failed prebuild accepted or not named: {r.stderr}")
    write(repo, {"setup.py": SETUP})
    ops = (repo / "aiter/ops.py").read_text()
    values = set()
    for value in "12":
        write(repo, {"aiter/ops.py": f"FLAG = '-DA'; ENV = {{'HIPCC_X': '{value}'}}"})
        values.add(digest())
    if len(values) != 2:
        raise AssertionError("A different variable value kept the digest")
    write(repo, {"aiter/ops.py": ops})
    for path, text, changes in (
        ("aiter/ops.py", "FLAG = '-DA'\nENV = {}\n\ndef new_op(): pass\n", False),
        ("aiter/ops.py", "FLAG = '-DA'\nENV = {'HIPCC_X': '1'}\n", True),
        ("setup.py", SETUP.replace("gen.h", "other.h"), True),
        ("setup.py", SETUP.replace('"header"', '"changed"'), True),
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
    # The build on disk must match exactly the modules for the selected target.
    out.write_text(base)

    def check(tree: Path, archs: str, ok: bool) -> None:
        r = script(DIGEST, tree, "--check", str(out), env={**env, "GPU_ARCHS": archs})
        if (r.returncode == 0) != ok:
            raise AssertionError(f"Unexpected --check result for {archs}: {r.stderr}")

    check(repo, SINGLE, False)
    bindir = tmp / "bin"
    write(bindir, {"ninja": "#!/bin/sh\n: > module_m.so\n"})
    (bindir / "ninja").chmod(0o755)
    for archs, other in ((SINGLE, DUAL), (DUAL, SINGLE)):
        build_repo = tmp / archs
        shutil.copytree(repo, build_repo)
        subprocess.run(
            [sys.executable, "setup.py"],
            cwd=build_repo,
            env={**env, "GPU_ARCHS": archs, "PATH": f"{bindir}:{env['PATH']}"},
            check=True,
        )
        check(build_repo, archs, True)
        check(build_repo, other, False)
        check(build_repo, "gfx942", False)
        extra = json.loads(base)
        extra[archs]["modules"]["missing"] = "digest"
        out.write_text(json.dumps(extra))
        check(build_repo, archs, False)
        out.write_text(base)
        source = build_repo / "aiter/jit/build/module_m/blob.staging/gen.cpp"
        old = source.read_text()
        source.write_text("other")
        check(build_repo, archs, False)
        source.write_text(old)
        check(build_repo, archs, True)
        write(build_repo, {"aiter/jit/build/extra/build/build.ninja": "extra"})
        check(build_repo, archs, False)


def setenv(values: dict[str, str]):
    old = {key: os.environ.get(key) for key in values}
    os.environ.update(values)

    def restore() -> None:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    return restore


def check_reuse_record_lookup(tmp: Path) -> None:
    reuse_dir = tmp / "reuse-record"
    reuse_dir.mkdir()
    wanted = "a" * 64
    commit = "b" * 40
    base = "c" * 40
    record = {
        "build_input_hash": wanted,
        "commit": commit,
        "python_tag": "cp312",
        "gpu_archs": ["gfx942", "gfx950"],
        "wheel_name": "amd_aiter-0.1-cp312-cp312-linux_x86_64.whl",
        "env": {},
        "codegen": {},
    }
    wheel = {
        "build_input_hash": wanted,
        "wheel_name": record["wheel_name"],
        "wheel_url": "https://example.invalid/amd_aiter.whl",
        "wheel_sha256": "d" * 64,
        "build_input_record": record,
    }

    def fake_get_json(url: str, *, token: str | None = None, timeout: int = 60):
        del token, timeout
        if url.endswith(
            "/actions/workflows/aiter-test.yaml/runs?branch=main&event=push&status=success&per_page=50"
        ):
            return {
                "workflow_runs": [
                    {"id": 1, "head_sha": "e" * 40},
                    {"id": 2, "head_sha": commit},
                ]
            }
        if url.endswith(f"/compare/{'e' * 40}...{base}"):
            return {"status": "diverged"}
        if url.endswith(f"/compare/{commit}...{base}"):
            return {"status": "ahead"}
        if url == "https://example.invalid/index/commits/" + commit + "/latest.json":
            return {"wheels": {"cp312": wheel}}
        raise AssertionError(f"Unexpected URL: {url}")

    restore_env = setenv(
        {
            "GITHUB_API_URL": "https://api.example.invalid",
            "GITHUB_REPOSITORY": "ROCm/aiter",
            "GH_TOKEN": "token",
            "BUILD_INPUT_HASH": wanted,
            "PR_BASE_SHA": base,
            "PYTHON_VERSION": "3.12",
            "AITER_MAIN_WHEEL_INDEX": "https://example.invalid/index",
        }
    )
    old_get_json = reuse.get_json
    try:
        reuse.get_json = fake_get_json
        if not reuse.find_embedded_record(reuse_dir):
            raise AssertionError("matching embedded record was not found")
        found = json.loads((reuse_dir / "record.json").read_text())
        if found["commit"] != commit or found["wheel_sha256"] != wheel["wheel_sha256"]:
            raise AssertionError(f"wrong embedded record written: {found}")
    finally:
        reuse.get_json = old_get_json
        restore_env()


def check_reuse_record_lookup_rejects_bad_candidates(tmp: Path) -> None:
    wanted = "a" * 64
    base = "c" * 40

    def run_case(wheel: dict | None, *, ancestor: bool = True) -> None:
        reuse_dir = (
            tmp / f"reuse-record-bad-{len(list(tmp.glob('reuse-record-bad-*')))}"
        )
        reuse_dir.mkdir()
        commit = "b" * 40

        def fake_get_json(url: str, *, token: str | None = None, timeout: int = 60):
            del token, timeout
            if url.endswith(
                "/actions/workflows/aiter-test.yaml/runs?branch=main&event=push&status=success&per_page=50"
            ):
                return {"workflow_runs": [{"id": 2, "head_sha": commit}]}
            if url.endswith(f"/compare/{commit}...{base}"):
                return {"status": "ahead" if ancestor else "diverged"}
            if (
                url
                == "https://example.invalid/index/commits/" + commit + "/latest.json"
            ):
                return {"wheels": {"cp312": wheel} if wheel is not None else {}}
            raise AssertionError(f"Unexpected URL: {url}")

        restore_env = setenv(
            {
                "GITHUB_API_URL": "https://api.example.invalid",
                "GITHUB_REPOSITORY": "ROCm/aiter",
                "GH_TOKEN": "token",
                "BUILD_INPUT_HASH": wanted,
                "PR_BASE_SHA": base,
                "PYTHON_VERSION": "3.12",
                "AITER_MAIN_WHEEL_INDEX": "https://example.invalid/index",
            }
        )
        old_get_json = reuse.get_json
        try:
            reuse.get_json = fake_get_json
            if reuse.find_embedded_record(reuse_dir):
                raise AssertionError(f"bad candidate was accepted: {wheel}")
            if (reuse_dir / "record.json").exists():
                raise AssertionError("bad candidate wrote record.json")
        finally:
            reuse.get_json = old_get_json
            restore_env()

    base_record = {
        "build_input_hash": wanted,
        "commit": "b" * 40,
        "python_tag": "cp312",
        "gpu_archs": ["gfx942", "gfx950"],
        "wheel_name": "amd_aiter-0.1-cp312-cp312-linux_x86_64.whl",
        "env": {},
        "codegen": {},
    }
    good_wheel = {
        "build_input_hash": wanted,
        "wheel_name": base_record["wheel_name"],
        "wheel_url": "https://example.invalid/amd_aiter.whl",
        "wheel_sha256": "d" * 64,
        "build_input_record": base_record,
    }
    hash_mismatch = {**good_wheel, "build_input_hash": "1" * 64}
    missing_record = {k: v for k, v in good_wheel.items() if k != "build_input_record"}
    wheel_name_mismatch = {
        **good_wheel,
        "build_input_record": {**base_record, "wheel_name": "other.whl"},
    }

    for wheel, ancestor in (
        (good_wheel, False),
        (hash_mismatch, True),
        (missing_record, True),
        (wheel_name_mismatch, True),
        (None, True),
    ):
        run_case(wheel, ancestor=ancestor)


def check_reuse_wheel_extract(tmp: Path) -> None:
    reuse_dir = tmp / "reuse-wheel"
    so_dir = reuse_dir / "so"
    so_dir.mkdir(parents=True)
    index = tmp / "index"
    index.mkdir()
    wheel_name = "amd_aiter-0.1-cp312-cp312-linux_x86_64.whl"
    wheel_path = index / wheel_name
    with zipfile.ZipFile(wheel_path, "w") as zf:
        for idx in range(10):
            zf.writestr(f"aiter/jit/module_{idx}.so", f"so {idx}")
    digest = hashlib.sha256(wheel_path.read_bytes()).hexdigest()
    wanted = "f" * 64
    record = {
        "build_input_hash": wanted,
        "commit": "1" * 40,
        "python_tag": "cp312",
        "gpu_archs": ["gfx942", "gfx950"],
        "wheel_name": wheel_name,
        "wheel_url": f"{index.as_uri()}/{wheel_name}",
        "wheel_sha256": digest,
    }
    restore_env = setenv(
        {
            "AITER_MAIN_WHEEL_INDEX": index.as_uri(),
            "BUILD_INPUT_HASH": wanted,
            "PYTHON_VERSION": "3.12",
            "GPU_ARCHS": "gfx950",
        }
    )
    try:
        if reuse.validate_and_extract_wheel(record, reuse_dir) != record["commit"]:
            raise AssertionError("wrong wheel commit returned")
        extracted = sorted(path.name for path in so_dir.glob("*.so"))
        if extracted != [f"module_{idx}.so" for idx in range(10)]:
            raise AssertionError(f"wrong kernels extracted: {extracted}")
    finally:
        restore_env()


def main() -> int:
    check_checkout()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        check_hash(root)
        check_digest(root)
        check_reuse_record_lookup(root)
        check_reuse_record_lookup_rejects_bad_candidates(root)
        check_reuse_wheel_extract(root)
    print("aiter_build_input_hash selftest passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
