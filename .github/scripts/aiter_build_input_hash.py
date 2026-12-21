#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Hash the inputs of the compiled modules (aiter/jit/*.so) of an aiter wheel.

Two builds with the same hash compile the same sources with the same
toolchain, so a PR whose hash matches a main build can take that build's
compiled modules instead of running the prebuild (see aiter-test.yaml).

The hash covers:
  * the tracked files the prebuild reads: csrc, hsa, gradlib, the 3rdparty
    submodule commits, aiter/jit, aiter/configs, setup.py, the packaging
    files and these scripts;
  * the aiter modules imported, transitively, by the Python the prebuild
    runs: setup.py, aiter/jit and the code generators in
    optCompilerConfig.json;
  * the build environment written by aiter_build_env.py inside the build
    container: the image ID, Python, torch, ROCm/hipcc, compiler, pip build
    dependencies and the environment variables setup.py reads.

GPU_ARCHS is not hashed: a build for more targets serves a PR built for
fewer, and the caller compares the target lists.

Usage:
  aiter_build_input_hash.py --env build-env.json [--repo .] [--rev HEAD]
                            [--out record.json] [--list]
Prints the hash. Exits non-zero if an input is modified in the work tree.
"""

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

SCHEMA = 1

# Tracked paths the prebuild reads (`python setup.py bdist_wheel` with
# PREBUILD_KERNELS=1), hashed in full.
ROOTS = (
    ".gitmodules",
    "3rdparty",
    "MANIFEST.in",
    "aiter/configs",
    "aiter/jit",
    "aiter_worker_limits.py",
    "csrc",
    "gradlib",
    "hsa",
    "pyproject.toml",
    "requirements.txt",
    "setup.py",
    ".github/scripts/aiter_build_env.py",
    ".github/scripts/aiter_build_input_hash.py",
    ".github/scripts/aiter_wheel_build.sh",
    ".github/scripts/aiter_wheel_build_deps.sh",
    # setup.py may run it to install triton.
    ".github/scripts/install_triton.sh",
)

# The Python the prebuild runs: setup.py, aiter/jit and the code generators
# named in optCompilerConfig.json (blob_gen_cmd). The aiter modules these
# import, transitively, are hashed too. Other scripts under csrc (tuners,
# benchmarks) are hashed as files but their imports are not followed.
CONFIG = "aiter/jit/optCompilerConfig.json"
RUN_ROOTS = ("setup.py", "aiter_worker_limits.py", "aiter/jit")

# Modules the code generators load by file path rather than by import, so
# the import scan cannot see them (csrc/kernels/nvfp4_moe/gen_instances.py
# load_op_module). They are hashed and their imports followed.
LOADED_BY_PATH = (
    "aiter/ops/moe_nvfp4_common.py",
    "aiter/ops/moe_nvfp4_dispatch.py",
)
PREFIXES = {
    "{AITER_CSRC_DIR}": "csrc",
    "{AITER_META_DIR}": "",
    "{AITER_ROOT_DIR}": "",
    "{AITER_GRADLIB_DIR}": "gradlib",
}

# Imports that cannot change the compiled modules. setup.py imports
# aiter.aot.flydsl for the FlyDSL AOT prebuild, which compiles FlyDSL kernels
# (not aiter/jit/*.so) and only when AITER_FLYDSL_AOT_PREBUILD_* is set, and
# aiter.utility.pretune only when PRETUNE_MODULES is set. aiter_build_env.py
# records every such variable, so a build that sets one hashes differently.
NOT_FOLLOWED = (
    "aiter.aot",
    "aiter.utility.pretune",
)

# aiter/__init__.py imports most of the package to register ops. The
# prebuild runs it on the way to the modules above; none of those imports
# generates or compiles C++, so it is hashed but its imports are not
# followed.
NOT_EXPANDED = ("aiter/__init__.py",)


def git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        stdout=subprocess.PIPE,
    ).stdout


def tracked(repo, rev):
    """{path: (mode, type, object id)} for every tracked entry at ``rev``,
    submodules as their commit."""
    out = git(repo, "ls-tree", "-r", "-z", "--full-tree", rev)
    entries = {}
    for rec in out.split(b"\0"):
        if not rec:
            continue
        meta, path = rec.split(b"\t", 1)
        mode, kind, oid = meta.decode().split()
        entries[path.decode()] = (mode, kind, oid)
    return entries


def under(path, prefix):
    return path == prefix or path.startswith(prefix + "/")


def module_files(name, entries):
    """Tracked files that importing aiter module ``name`` executes."""
    parts = name.split(".")
    files = []
    for i in range(1, len(parts) + 1):
        base = "/".join(parts[:i])
        if f"{base}/__init__.py" in entries:
            files.append(f"{base}/__init__.py")
        elif i == len(parts) and f"{base}.py" in entries:
            files.append(f"{base}.py")
    return files


def imports(path, source):
    """(absolute module names, plain top-level names) imported by ``path``."""
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as e:
        # Its imports would go unseen; run the hash with the build's Python.
        sys.exit(f"Cannot parse {path}: {e}")
    pkg = path.rsplit("/", 1)[0].replace("/", ".") if "/" in path else ""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = pkg.split(".")
                base = parts[: len(parts) - node.level + 1]
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            found.add(mod)
            found.update(f"{mod}.{alias.name}" for alias in node.names)
    return found


def generators(entries, config):
    """The code generator scripts named in optCompilerConfig.json."""
    text = json.dumps(json.loads(config))
    scripts = set()
    for prefix, rel in PREFIXES.items():
        for m in re.finditer(re.escape(prefix) + r"/([A-Za-z0-9_./-]+?\.py)", text):
            path = f"{rel}/{m.group(1)}" if rel else m.group(1)
            if path in entries:
                scripts.add(path)
    return scripts


def local_files(path, name, entries):
    """Files a script at ``path`` imports as ``name`` from its own directory
    or from aiter/jit/utils (both on its sys.path)."""
    files = []
    for d in (path.rsplit("/", 1)[0] if "/" in path else "", "aiter/jit/utils"):
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            base = "/".join(([d] if d else []) + parts[:i])
            if f"{base}/__init__.py" in entries:
                files.append(f"{base}/__init__.py")
            elif i == len(parts) and f"{base}.py" in entries:
                files.append(f"{base}.py")
    return files


def input_paths(repo, entries):
    paths = {p for p in entries if any(under(p, r) for r in ROOTS)}
    config = git(repo, "cat-file", "blob", entries[CONFIG][2])
    todo = sorted(
        {p for p in paths if p.endswith(".py") and any(under(p, r) for r in RUN_ROOTS)}
        | generators(entries, config)
        | {p for p in LOADED_BY_PATH if p in entries}
    )
    seen = set(todo)
    while todo:
        path = todo.pop()
        paths.add(path)
        if path in NOT_EXPANDED:
            continue
        source = git(repo, "cat-file", "blob", entries[path][2])
        for mod in imports(path, source):
            if any(mod == n or mod.startswith(n + ".") for n in NOT_FOLLOWED):
                continue
            if mod == "aiter" or mod.startswith("aiter."):
                found = module_files(mod, entries)
            else:
                found = local_files(path, mod, entries)
            for f in found:
                if f not in seen:
                    seen.add(f)
                    todo.append(f)
    return sorted(paths)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default=".")
    ap.add_argument("--rev", default="HEAD")
    ap.add_argument("--env", required=True, help="JSON from aiter_build_env.py")
    ap.add_argument("--out", help="write the hash and its inputs here")
    ap.add_argument("--list", action="store_true", help="print the input paths")
    args = ap.parse_args()

    repo = Path(args.repo)
    entries = tracked(repo, args.rev)
    paths = input_paths(repo, entries)

    if args.rev == "HEAD":
        # The hash names the committed tree, so the work tree that is built
        # must hold exactly that: no modified or untracked input, and every
        # submodule checked out at its recorded commit.
        inputs = set(paths)
        status = git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all")
        fields = iter(status.split(b"\0"))
        dirty = []
        for rec in fields:
            if len(rec) < 4:
                continue
            changed = [rec[3:].decode(errors="replace")]
            if rec[:1] in b"RC":  # a rename or copy: the source path follows
                changed.append(next(fields, b"").decode(errors="replace"))
            if any(p in inputs or any(under(p, r) for r in ROOTS) for p in changed):
                dirty.append(rec.decode(errors="replace"))
        if dirty:
            sys.exit("Build inputs differ from HEAD:\n" + "\n".join(dirty[:20]))
        for line in (
            git(repo, "submodule", "status", "--recursive").decode().splitlines()
        ):
            if line[:1] in "+-U":
                sys.exit(f"Submodule not at its recorded commit: {line}")

    env = json.loads(Path(args.env).read_text())
    h = hashlib.sha256()
    h.update(f"aiter-build-input/{SCHEMA}\n".encode())
    for p in paths:
        mode, kind, oid = entries[p]
        h.update(f"{mode} {kind} {oid}\t{p}\n".encode())
    h.update(b"\0env\0")
    h.update(json.dumps(env, sort_keys=True, separators=(",", ":")).encode())
    digest = h.hexdigest()

    if args.list:
        for p in paths:
            print(p, file=sys.stderr)
    if args.out:
        Path(args.out).write_text(
            json.dumps(
                {
                    "schema": SCHEMA,
                    "build_input_hash": digest,
                    "commit": git(repo, "rev-parse", args.rev).decode().strip(),
                    "files": len(paths),
                    "env": env,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
    print(digest)


if __name__ == "__main__":
    main()
