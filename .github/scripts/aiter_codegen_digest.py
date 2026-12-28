#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Digest what the prebuild hands to the compiler.

Python and the tuning CSVs reach aiter/jit/*.so only through the sources they
generate and the compile commands. So the build-input hash
(aiter_build_input_hash.py) takes this digest instead of those files, and a
change to an op's Python or to a FlyDSL row keeps the hash.

  aiter_codegen_digest.py --out FILE [--repo .]
      Run setup.py with a stand-in for Ninja on a fresh copy per target list.
      For each list, record the generated sources and build.ninja per module,
      and a digest of the variables the build changes for the compiler.
  aiter_codegen_digest.py --check FILE [--repo .]
      Exit non-zero unless the build tree a full prebuild left in
      aiter/jit/build matches the module digests for GPU_ARCHS.
"""

import argparse
import hashlib
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# In the stand-in, a build "succeeds" with an empty library. It leaves the
# environment the compiler would have got next to it.
NINJA = """#!/bin/sh
case "$*" in *--version*) echo 1.13.0; exit 0;; esac
env -0 > .compile-env
target=$(sed -n 's/^default //p' build.ninja | tail -n 1)
[ -n "$target" ] && : > "$target"
"""


# Both main and PRs must hash both branches of target-dependent generators.
TARGETS = ("gfx942;gfx950", "gfx950")

# Differ between Ninja runs without changing what they build: the shell's own
# variables and the worker budget (aiter_worker_limits.py).
ENV_IGNORED = {"_", "OLDPWD", "PWD", "SHLVL", "AITER_MAX_JOBS"}


def rocm_roots():
    """ROCm roots that may appear in generated Ninja files."""
    roots = []
    hipcc = shutil.which("hipcc")
    if hipcc:
        root = os.path.dirname(os.path.dirname(os.path.realpath(hipcc)))
        if os.path.basename(root) == "hip":
            root = os.path.dirname(root)
        roots.append(root)
    for root in (
        os.environ.get("ROCM_HOME"),
        os.environ.get("ROCM_PATH"),
        "/opt/rocm",
    ):
        if root and root not in roots:
            roots.append(root)
    return roots


def copy_repo(repo, dst):
    def ignore(path, names):
        rel = os.path.relpath(path, repo)
        if rel == ".":
            return {".git", ".aiter-sccache", "aiter_meta", "build", "dist"} & set(
                names
            )
        if rel == os.path.join("aiter", "jit"):
            return {n for n in names if n == "build" or n.endswith(".so")}
        return set()

    shutil.copytree(repo, dst, symlinks=True, ignore=ignore)


def run_codegen(repo):
    """In a child process: run setup.py in ``repo`` up to setup()."""
    import setuptools

    os.chdir(repo)
    sys.path.insert(0, str(repo))
    sys.argv = ["setup.py", "bdist_wheel"]
    setuptools.setup = lambda *args, **kwargs: None
    runpy.run_path("setup.py", run_name="__main__")


def generate(repo, dst, archs):
    copy_repo(repo, dst)
    with tempfile.TemporaryDirectory() as tmp:
        bindir = Path(tmp)
        (bindir / "ninja").write_text(NINJA)
        (bindir / "ninja").chmod(0o755)
        env = dict(os.environ, PREBUILD_KERNELS="1", GPU_ARCHS=archs)
        env["PATH"] = f"{bindir}{os.pathsep}{env['PATH']}"
        # setup.py would download and install Triton, which no module uses.
        env["AITER_USE_SYSTEM_TRITON"] = "1"
        r = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--run-codegen", str(dst)],
            env=env,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
    if r.returncode:
        # The target lists run side by side: end with the log of the failed one.
        sys.exit(f"{r.stdout}\nThe prebuild for {archs} exited with {r.returncode}")
    print(r.stdout, file=sys.stderr)
    return env


def without_root(data, root):
    """``data`` with the checkout path ``root`` replaced. Only whole paths, also
    after -I or -L: the build runs in /workspace, which may be in other text."""

    def drop_flag(value, flag):
        return re.sub(
            rb"(^|[ \t])" + flag + rb"(?:[ \t]+|(?=\r?\n|$))",
            rb"\1",
            value,
            flags=re.MULTILINE,
        )

    root = re.escape(os.fsencode(root))
    # The path comes first in the pattern, which makes the search fast.
    start = rb"(?:(?<![\w./-]" + root + rb")|(?<=-[IL]" + root + rb"))"
    path = root + start + rb"(?![\w-]|\.\w)"
    data = re.sub(path, b"@REPO@", data)

    # sccache only affects how object files are reached; its checkout-local
    # binary/cache path must not make the generated compile-command digest
    # differ between the temporary codegen copy and the real /workspace build.
    for value in (b"/workspace/.aiter-sccache", b"@REPO@/.aiter-sccache"):
        data = data.replace(value, b"@SCCACHE_ROOT@")
    for env_name, marker in (
        ("AITER_SCCACHE_ROOT", b"@SCCACHE_ROOT@"),
        ("SCCACHE", b"@SCCACHE@"),
    ):
        value = os.environ.get(env_name)
        if value:
            data = data.replace(os.fsencode(value), marker)
    # A sccache build routes HIP compiles through ROCm clang with explicit HIP
    # language flags. The build-input digest names the compiler inputs, not the
    # cache transport, so normalize the sccache rule back to the canonical hipcc
    # shape used by main and by non-sccache builds.
    sccache = rb"(?:@SCCACHE@|@SCCACHE_ROOT@/bin/[^\s]+/sccache)"
    for rocm in rocm_roots():
        hipcc = os.fsencode(os.path.join(rocm, "bin", "hipcc"))
        for clang in (
            os.path.join(rocm, "bin", "amdclang++"),
            os.path.join(rocm, "llvm", "bin", "clang++"),
            os.path.join(rocm, "llvm", "bin", "amdclang++"),
        ):
            data = re.sub(sccache + rb" " + re.escape(os.fsencode(clang)), hipcc, data)
        data = drop_flag(data, re.escape(os.fsencode(f"--rocm-path={rocm}")))
    data = drop_flag(data, rb"-x\s+hip")
    return data


def digests(repo):
    """{module: digest} of the build directories under aiter/jit/build."""
    root = os.path.realpath(repo)
    result = {}
    build = Path(repo) / "aiter" / "jit" / "build"
    for ninja in sorted(build.glob("*/build/build.ninja")):
        module = ninja.parent.parent
        files = [ninja]
        for sub in ("build/srcs", "build/include", "blob.staging"):
            files += sorted(
                p
                for p in (module / sub).rglob("*")
                # Dot files are the markers of jit_cache.py, unique to a run.
                if p.is_file() and not p.name.startswith(".")
            )
        h = hashlib.sha256()
        for f in files:
            data = without_root(f.read_bytes(), root)
            name = f.relative_to(module).as_posix()
            h.update(f"{name}\t{hashlib.sha256(data).hexdigest()}\n".encode())
        result[module.name] = h.hexdigest()
    return result


def changed_environment(repo, start):
    """Digest of the variables that differ from ``start`` in the Ninja runs."""
    root = os.path.realpath(repo)
    changes = set()
    for f in (Path(repo) / "aiter/jit/build").glob("*/build/.compile-env"):
        text = without_root(f.read_bytes(), root).decode(errors="replace")
        env = dict(v.split("=", 1) for v in text.split("\0") if "=" in v)
        for name in (env.keys() | start.keys()) - ENV_IGNORED:
            if env.get(name) != start.get(name):
                changes.add((name, str(env.get(name))))
    print(f"Variables the build changes: {sorted(changes)}", file=sys.stderr)
    return hashlib.sha256(json.dumps(sorted(changes)).encode()).hexdigest()


def for_target(repo, archs):
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(os.path.realpath(tmp)) / "repo"
        start = generate(repo, copy, archs)
        found = digests(copy)
        if not found:
            sys.exit(f"The prebuild generated no modules for {archs}")
        print(f"Digested the generated sources of {len(found)} modules for {archs}")
        return {"modules": found, "environment": changed_environment(copy, start)}


def read_codegen(path):
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or set(data) != set(TARGETS):
        sys.exit(f"Expected codegen results for {TARGETS} in {path}")
    for archs, result in data.items():
        if not (
            isinstance(result, dict)
            and isinstance(result.get("modules"), dict)
            and result["modules"]
            and result.get("environment")
        ):
            sys.exit(f"Incomplete codegen result for {archs} in {path}")
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default=".")
    ap.add_argument("--out", help="generate the sources and write their digests")
    ap.add_argument("--check", help="compare the existing build tree with this file")
    ap.add_argument("--run-codegen", metavar="DIR", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.run_codegen:
        run_codegen(Path(args.run_codegen))
        return
    repo = Path(args.repo).resolve()
    archs = os.environ.get("GPU_ARCHS")
    if archs not in TARGETS:
        sys.exit(f"Unsupported GPU_ARCHS={archs!r}, expected one of {TARGETS}")
    if args.check:
        want = read_codegen(args.check)[archs]["modules"]
        got = digests(repo)
        differ = sorted(
            m for m in want.keys() | got.keys() if want.get(m) != got.get(m)
        )
        if differ or not got:
            sys.exit(
                f"The {archs} build tree ({len(got)} modules) differs from the digests in"
                f" {args.check} ({len(want)}): {differ[:20]}"
            )
        print(f"All {len(got)} modules for {archs} match their source digests.")
        return
    if not args.out:
        ap.error("--out or --check is required")
    with ThreadPoolExecutor(len(TARGETS)) as executor:
        runs = executor.map(lambda archs: for_target(repo, archs), TARGETS)
        result = dict(zip(TARGETS, runs))
    Path(args.out).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
