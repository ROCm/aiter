#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Hash the inputs of the compiled modules (aiter/jit/*.so) of an aiter wheel.

Two builds with the same hash compile the same sources with the same
toolchain, so a PR whose hash matches a main build can take that build's
compiled modules instead of running the prebuild (see aiter-test.yaml).

The hash fails closed: it covers every tracked file except the ones listed in
EXCLUDED, which the prebuild does not read. A new file or directory is
hashed unless it is added there. On top of that:
  * C/C++/assembly sources and headers are hashed even inside EXCLUDED, since
    hipcc may include them;
  * the modules imported, transitively, by the Python the prebuild runs are
    hashed even inside EXCLUDED: every import of setup.py, aiter/jit, the code
    generators in optCompilerConfig.json and their helper scripts, and the
    module-level imports of the aiter modules these reach (aiter/__init__.py
    included). A function-level import in an aiter module only runs when the
    function is called; --check-reads catches one the build does run;
  * main's full builds log every repository file Python opens during the
    build (aiter_build_read_audit.py) and publish no record when one of them
    is not hashed (--check-reads).
The build environment written by aiter_build_env.py inside the build
container is hashed too: the image ID, Python, torch, ROCm/hipcc, compiler,
pip build dependencies and the environment variables.

GPU_ARCHS is not hashed: a build for more targets serves a PR built for
fewer, and the caller compares the target lists.

Usage:
  aiter_build_input_hash.py --env build-env.json [--repo .] [--rev HEAD]
                            [--out record.json] [--list]
      Print the hash. Exit non-zero if an input is modified in the work tree.
  aiter_build_input_hash.py --check-reads DIR [--repo .] [--rev HEAD]
      Exit non-zero if a file logged in DIR by aiter_build_read_audit.py is
      tracked but not hashed, or if the log looks incomplete.
"""

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

SCHEMA = 2

# Tracked paths the prebuild does not read. Everything else is hashed.
# Only add a path here if no part of `python setup.py bdist_wheel` with
# PREBUILD_KERNELS=1 reads it; --check-reads verifies this on main.
EXCLUDED = (
    # Documentation, tests and repository metadata.
    ".claude",
    ".clang-format",
    ".clang-tidy",
    ".gitattributes",
    ".githooks",
    ".gitignore",
    "CONTACTS.md",
    "CONTRIBUTE.md",
    "LICENSE",
    "README.md",
    "REVIEWERS.md",
    "aiter_logs",
    "docs",
    "op_tests",
    "tests",
    # CI configuration. The build itself runs .github/scripts, which is hashed.
    ".github",
    # Python that runs at import or call time, not in the prebuild: FlyDSL,
    # its opt-in AOT prebuild (AITER_FLYDSL_AOT_PREBUILD_*, recorded in the
    # environment), Triton and moev2.
    "aiter/aot",
    "aiter/moev2",
    "aiter/ops/flydsl",
    "aiter/ops/triton",
)
# Hashed even though they are under EXCLUDED.
NOT_EXCLUDED = (".github/scripts",)

# Hashed wherever they are: hipcc may include them.
SOURCE_SUFFIXES = {
    ".S",
    ".c",
    ".cc",
    ".cl",
    ".cmake",
    ".co",
    ".cpp",
    ".cu",
    ".cuh",
    ".cxx",
    ".h",
    ".hh",
    ".hip",
    ".hpp",
    ".hsaco",
    ".hxx",
    ".inc",
    ".inl",
    ".ipp",
    ".ll",
    ".s",
}

# The Python the prebuild runs: setup.py, aiter/jit and the code generators
# named in optCompilerConfig.json (blob_gen_cmd). The aiter modules these
# import, transitively, are hashed even when under EXCLUDED.
CONFIG = "aiter/jit/optCompilerConfig.json"
RUN_ROOTS = ("setup.py", "aiter_worker_limits.py", "aiter/jit")
PREFIXES = {
    "{AITER_CSRC_DIR}": "csrc",
    "{AITER_META_DIR}": "",
    "{AITER_ROOT_DIR}": "",
    "{AITER_GRADLIB_DIR}": "gradlib",
}

# Untracked files here make the work tree differ from the hashed commit.
# Other untracked files (CI scratch files at the top level, tests) do not.
UNTRACKED_CHECKED = ("3rdparty", "aiter", "csrc", "gradlib", "hsa")

# Files every full prebuild reads; their absence means the read log is
# incomplete.
EXPECTED_READS = ("aiter/jit/core.py", CONFIG)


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


def excluded(path):
    if any(under(path, p) for p in NOT_EXCLUDED):
        return False
    if Path(path).suffix in SOURCE_SUFFIXES:
        return False
    return any(under(path, p) for p in EXCLUDED)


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


def imports(path, source, everywhere):
    """Absolute module names imported by ``path``: all of them, or only the
    ones that run on import (outside function bodies)."""
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as e:
        # Its imports would go unseen; run the hash with the build's Python.
        sys.exit(f"Cannot parse {path}: {e}")
    pkg = path.rsplit("/", 1)[0].replace("/", ".") if "/" in path else ""
    found = set()
    todo = [tree]
    while todo:
        for node in ast.iter_child_nodes(todo.pop()):
            if not everywhere and isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
            ):
                continue
            todo.append(node)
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
    paths = {p for p in entries if not excluded(p)}
    config = git(repo, "cat-file", "blob", entries[CONFIG][2])
    todo = sorted(
        {
            p
            for p in entries
            if p.endswith(".py") and any(under(p, r) for r in RUN_ROOTS)
        }
        | generators(entries, config)
    )
    seen = set(todo)
    while todo:
        path = todo.pop()
        paths.add(path)
        source = git(repo, "cat-file", "blob", entries[path][2])
        # Scripts the build runs: every import. aiter modules (outside
        # aiter/jit): the imports that run when the module is imported.
        script = not under(path, "aiter") or under(path, "aiter/jit")
        for mod in imports(path, source, script):
            if mod == "aiter" or mod.startswith("aiter."):
                found = module_files(mod, entries)
            else:
                found = local_files(path, mod, entries)
            for f in found:
                if f not in seen:
                    seen.add(f)
                    todo.append(f)
    return sorted(paths)


def check_worktree(repo, inputs):
    """Exit if the work tree is not exactly the hashed commit."""
    status = git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    fields = iter(status.split(b"\0"))
    dirty = []
    for rec in fields:
        if len(rec) < 4:
            continue
        changed = [rec[3:].decode(errors="replace")]
        if rec[:1] in b"RC":  # a rename or copy: the source path follows
            changed.append(next(fields, b"").decode(errors="replace"))
        if rec[:2] == b"??":
            bad = any(
                any(under(p, r) for r in UNTRACKED_CHECKED)
                or ("/" not in p and p.endswith(".py"))
                for p in changed
            )
        else:
            bad = any(p in inputs for p in changed)
        if bad:
            dirty.append(rec.decode(errors="replace"))
    if dirty:
        sys.exit("Build inputs differ from HEAD:\n" + "\n".join(dirty[:20]))
    for line in git(repo, "submodule", "status", "--recursive").decode().splitlines():
        if line[:1] in "+-U":
            sys.exit(f"Submodule not at its recorded commit: {line}")


def check_reads(repo, entries, paths, log_dir):
    """Exit non-zero if the build read a tracked file that is not hashed."""
    inputs = set(paths)
    gitlinks = [p for p in inputs if entries[p][1] == "commit"]
    root = os.path.realpath(repo)
    reads = set()
    logs = sorted(Path(log_dir).glob("*.log"))
    for log in logs:
        for line in log.read_text(errors="replace").splitlines():
            if not line:
                continue
            real = os.path.realpath(line)
            if real == root or not real.startswith(root + os.sep):
                continue
            reads.add(Path(os.path.relpath(real, root)).as_posix())
    errors = sorted(Path(log_dir).glob("*.err"))
    if errors:
        sys.exit(
            f"The read audit failed to log reads in {len(errors)} processes:\n"
            + errors[0].read_text(errors="replace")[:2000]
        )
    missing = [p for p in EXPECTED_READS if p not in reads]
    if missing:
        sys.exit(
            f"The read log in {log_dir} ({len(logs)} files, {len(reads)} paths)"
            f" is incomplete: no read of {missing}."
        )
    unhashed = sorted(
        p
        for p in reads
        if p in entries and p not in inputs and not any(under(p, g) for g in gitlinks)
    )
    if unhashed:
        sys.exit(
            "The build read tracked files that are not build inputs. Remove"
            " their directory from EXCLUDED in aiter_build_input_hash.py:\n"
            + "\n".join(unhashed[:50])
        )
    print(
        f"All {len(reads)} repository files the build read are hashed"
        f" ({len(logs)} processes logged)."
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default=".")
    ap.add_argument("--rev", default="HEAD")
    ap.add_argument("--env", help="JSON from aiter_build_env.py")
    ap.add_argument("--out", help="write the hash and its inputs here")
    ap.add_argument("--list", action="store_true", help="print the input paths")
    ap.add_argument(
        "--check-reads",
        metavar="DIR",
        help="check the files logged by aiter_build_read_audit.py instead",
    )
    args = ap.parse_args()

    repo = Path(args.repo)
    entries = tracked(repo, args.rev)
    paths = input_paths(repo, entries)

    if args.check_reads:
        check_reads(repo, entries, paths, args.check_reads)
        return
    if not args.env:
        ap.error("--env is required")

    if args.rev == "HEAD":
        # The hash names the committed tree, so the work tree that is built
        # must hold exactly that.
        check_worktree(repo, set(paths))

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
