#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Digest what the prebuild hands to the compiler.

Python and the tuning CSVs reach aiter/jit/*.so only through the sources they
generate and the compile commands. So the build-input hash
(aiter_build_input_hash.py) takes this digest instead of those files, and a
change to an op's Python or to a FlyDSL row keeps the hash.

  aiter_codegen_digest.py --out FILE [--repo .]
      Run setup.py's prebuild on a copy of the repository with a stand-in for
      ninja, so that everything but the compilation runs, and write
      {module: digest} of the generated sources and build.ninja files.
      GPU_ARCHS selects the targets, as in the build.
  aiter_codegen_digest.py --check FILE [--repo .]
      Exit non-zero unless the build tree a full prebuild left in
      aiter/jit/build has exactly these digests.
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
from pathlib import Path

# In the stand-in, a build "succeeds" with an empty library.
NINJA = """#!/bin/sh
case "$*" in *--version*) echo 1.13.0; exit 0;; esac
target=$(sed -n 's/^default //p' build.ninja | tail -n 1)
[ -n "$target" ] && : > "$target"
"""


def copy_repo(repo, dst):
    def ignore(path, names):
        rel = os.path.relpath(path, repo)
        if rel == ".":
            return {".git", "aiter_meta", "build", "dist"} & set(names)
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


def generate(repo, dst):
    copy_repo(repo, dst)
    bindir = Path(tempfile.mkdtemp())
    (bindir / "ninja").write_text(NINJA)
    (bindir / "ninja").chmod(0o755)
    env = dict(os.environ, PREBUILD_KERNELS="1")
    env["PATH"] = f"{bindir}{os.pathsep}{env['PATH']}"
    subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--run-codegen", str(dst)],
        env=env,
        check=True,
        stdout=sys.stderr,
    )
    shutil.rmtree(bindir)


def normalized_ninja(data):
    """build.ninja without the order of its -isystem directories, which
    cpp_extension.py takes from a set (it changes from run to run)."""
    lines = []
    for line in data.decode().splitlines():
        dirs = sorted(re.findall(r"-isystem \S+", line))
        if dirs:
            line = " ".join([re.sub(r"-isystem \S+ ?", "", line), *dirs])
        lines.append(line)
    return "\n".join(lines).encode()


def digests(repo):
    """{module: digest} of the build directories under aiter/jit/build."""
    root = os.fsencode(os.path.realpath(repo))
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
            data = f.read_bytes().replace(root, b"@REPO@")
            if f == ninja:
                data = normalized_ninja(data)
            name = f.relative_to(module).as_posix()
            h.update(f"{name}\t{hashlib.sha256(data).hexdigest()}\n".encode())
        result[module.name] = h.hexdigest()
    return result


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
    if args.check:
        want = json.loads(Path(args.check).read_text())
        got = digests(repo)
        differ = sorted(
            m for m in want.keys() | got.keys() if want.get(m) != got.get(m)
        )
        if differ or not got:
            sys.exit(
                f"The build tree ({len(got)} modules) differs from the digests in"
                f" {args.check} ({len(want)}): {differ[:20]}"
            )
        print(f"The generated sources of all {len(got)} modules match their digests.")
        return
    if not args.out:
        ap.error("--out or --check is required")
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(os.path.realpath(tmp)) / "repo"
        generate(repo, copy)
        found = digests(copy)
    if not found:
        sys.exit("The prebuild generated no module")
    Path(args.out).write_text(json.dumps(found, indent=2, sort_keys=True) + "\n")
    print(f"Digested the generated sources of {len(found)} modules")


if __name__ == "__main__":
    main()
