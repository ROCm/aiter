#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Hash the inputs of the compiled modules (aiter/jit/*.so) of an aiter wheel.

Two builds with the same hash compile the same sources with the same
toolchain, so a PR whose hash matches a main build can take that build's
compiled modules instead of running the prebuild (see aiter-test.yaml).

The hash has three parts:
  * the digest of the sources the prebuild generates and of its compile
    commands (aiter_codegen_digest.py). Python and the tuning CSVs reach the
    compiled modules through these, so the files themselves are not hashed:
    a change to an op's Python, or to a row that generates no code, keeps the
    hash. Only the Python that drives the build is hashed (BUILD_DRIVER);
  * every other tracked file, which the compiler may read. This fails closed:
    a new file or directory is hashed unless it is listed in EXCLUDED, and
    even there only documentation and data files are left out; a header, an
    assembly or binary file or a script is hashed, except the test scripts
    and test data named in TEST_ONLY;
  * the build environment written by aiter_build_env.py inside the build
    container: the image ID, Python, torch, ROCm/hipcc, compiler, pip build
    dependencies and the environment variables.
The work tree is checked against HEAD both when hashing and right before the
build (--check-worktree). After a full build, main publishes a record only if
the build tree matches the digest (aiter_codegen_digest.py --check) and its
compile commands name no path that is not hashed (--check-ninja).

GPU_ARCHS is not hashed: a build for more targets serves a PR built for
fewer, and the caller compares the target lists. The digest is always taken
for both the main and single-target PR builds.

Usage:
  aiter_build_input_hash.py --env build-env.json --codegen codegen.json
                            [--repo .] [--rev HEAD] [--out record.json] [--list]
      Print the hash. Exit non-zero if an input is modified in the work tree.
  aiter_build_input_hash.py --check-ninja [--repo .] [--rev HEAD]
      Exit non-zero if a compile command of the build tree names a file or
      directory of the repository that is not hashed.
  aiter_build_input_hash.py --check-worktree [--repo .]
      Exit non-zero if the work tree differs from HEAD.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from aiter_codegen_digest import read_codegen

SCHEMA = 4

# Tracked paths the compiler does not read. Everything else is hashed, but for
# the files the codegen digest covers (CODEGEN_SUFFIXES). --check-ninja checks
# the include directories after full builds.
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
    # CI configuration. The build itself runs .github/scripts, which is hashed
    # except for TEST_ONLY.
    ".github",
    # FlyDSL, Triton and moev2: no source of a compiled module.
    "aiter/aot",
    "aiter/moev2",
    "aiter/ops/flydsl",
    "aiter/ops/triton",
)
# Hashed even though they are under EXCLUDED.
NOT_EXCLUDED = (".github/scripts", "aiter/jit/utils")
# Files that only select or run the tests, on the built wheel, and their data:
# left out whatever their type, even under NOT_EXCLUDED. Name each script; a
# new file in .github/scripts is hashed.
TEST_ONLY = (
    ".github/aiter-test-selection",
    ".github/scripts/aiter_test.sh",
    ".github/scripts/select_aiter_tests.py",
    ".github/scripts/select_aiter_tests_selftest.py",
    ".github/scripts/select_triton_tests.py",
    ".github/scripts/split_tests.sh",
    ".github/scripts/update_split_test_times.py",
    ".github/split-test-times",
    "tests/moe_dispatch/golden",
)

# Under an EXCLUDED directory only files of these types are left out:
# documentation and data. Any other file there (a header, an assembly or
# binary file, a script) is hashed, since hipcc or a shell may read it.
EXCLUDED_SUFFIXES = {
    ".gif",
    ".ipynb",
    ".jpeg",
    ".jpg",
    ".json",
    ".png",
    ".rst",
    ".svg",
    ".txt",
    ".yaml",
    ".yml",
}

# Files the compiler never reads, anywhere but under NOT_EXCLUDED: what they
# do to the compiled modules is in the generated sources and compile commands
# that aiter_codegen_digest.py digests.
CODEGEN_SUFFIXES = {".csv", ".md", ".py", ".pyi"}
CODEGEN_FILES = ("aiter/jit/optCompilerConfig.json",)
# Hash the entire driver, including helpers and decorators. New utilities
# under aiter/jit/utils are included by default via NOT_EXCLUDED. A rename
# of a required driver must be reviewed before reuse can resume.
BUILD_DRIVER = (
    "aiter/jit/core.py",
    "aiter/jit/utils/cpp_extension.py",
    "aiter/jit/utils/jit_cache.py",
    "setup.py",
)

# Untracked files the CI writes into the checkout around the build. Any other
# untracked (and not ignored) file makes the work tree differ from the hashed
# commit.
UNTRACKED_ALLOWED = (
    ".aiter-",  # a prefix: .aiter-build-env.json, .aiter-codegen.json, ...
    "aiter_build_record/",
    "aiter_wheels/",
    "build-inputs/",
    "build-inputs-out/",
)

# The ninja files of the prebuilt modules, and the copy of the sources they
# compile (setup.py prepare_packaging).
NINJA_FILES = "aiter/jit/build/*/build/build.ninja"
META = "aiter_meta"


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


def from_codegen(path):
    """Whether ``path`` is covered by the codegen digest instead of hashed."""
    if path in BUILD_DRIVER or any(under(path, p) for p in NOT_EXCLUDED):
        return False
    return path in CODEGEN_FILES or Path(path).suffix in CODEGEN_SUFFIXES


def excluded(path, directory=False):
    """Whether ``path`` (a file, or a directory if ``directory``) is left out
    of the hash."""
    if any(under(path, p) for p in TEST_ONLY):
        return True
    if any(under(path, p) for p in NOT_EXCLUDED):
        return False
    if not directory and from_codegen(path):
        return True
    if path in EXCLUDED:
        return True
    if not any(path.startswith(p + "/") for p in EXCLUDED):
        return False
    return directory or Path(path).suffix in EXCLUDED_SUFFIXES


def input_paths(entries):
    paths = sorted(p for p in entries if not excluded(p))
    missing = sorted(set(BUILD_DRIVER) - set(paths))
    if missing:
        sys.exit(f"Missing build drivers: {missing}. Update BUILD_DRIVER.")
    return paths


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
            bad = any(not p.startswith(UNTRACKED_ALLOWED) for p in changed)
        else:
            bad = any(p in inputs or from_codegen(p) for p in changed)
        if bad:
            dirty.append(rec.decode(errors="replace"))
    if dirty:
        sys.exit("Build inputs differ from HEAD:\n" + "\n".join(dirty[:20]))
    for line in git(repo, "submodule", "status", "--recursive").decode().splitlines():
        if line[:1] in "+-U":
            sys.exit(f"Submodule not at its recorded commit: {line}")


def check_ninja(repo, entries, inputs):
    """Exit non-zero if a compile command of the full build names a tracked
    file, or an include directory, that is not hashed. hipcc gives Ninja no
    list of the headers it read, so this goes by the directories."""
    gitlinks = [p for p in inputs if entries[p][1] == "commit"]
    root = os.path.realpath(repo)
    files = sorted(Path(repo).glob(NINJA_FILES))
    if not files:
        sys.exit(f"No {NINJA_FILES} in {repo}")
    named = set()
    for ninja in files:
        for token in ninja.read_text(errors="replace").split():
            token = token.split("=", 1)[-1]
            if token.startswith("-") and len(token) > 2:
                token = token[2:]
            if token.startswith(root + os.sep):
                named.add(token)
    bad = set()
    for token in named:
        real = os.path.realpath(token)
        rel = Path(os.path.relpath(real, root)).as_posix()
        # setup.py builds from a copy of csrc, hsa, gradlib and 3rdparty.
        if rel.startswith(META + "/"):
            rel = rel[len(META) + 1 :]
        if any(under(rel, g) for g in gitlinks):
            continue
        # setup.py has deleted aiter_meta by now: look at the original.
        if os.path.isdir(os.path.join(root, rel)):
            if excluded(rel, directory=True):
                bad.add(rel + "/")
        elif rel in entries and rel not in inputs:
            bad.add(rel)
    if bad:
        sys.exit(
            "Compile commands name paths that are not build inputs. Remove"
            " them from EXCLUDED in aiter_build_input_hash.py:\n"
            + "\n".join(sorted(bad)[:50])
        )
    print(f"All repository paths in {len(files)} build.ninja files are hashed.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", default=".")
    ap.add_argument("--rev", default="HEAD")
    ap.add_argument("--env", help="JSON from aiter_build_env.py")
    ap.add_argument("--codegen", help="JSON from aiter_codegen_digest.py")
    ap.add_argument("--out", help="write the hash and its inputs here")
    ap.add_argument("--list", action="store_true", help="print the input paths")
    ap.add_argument(
        "--check-ninja",
        action="store_true",
        help="only check the compile commands of a full build",
    )
    ap.add_argument(
        "--check-worktree",
        action="store_true",
        help="only check that the work tree is HEAD (right before the build)",
    )
    args = ap.parse_args()

    repo = Path(args.repo)
    entries = tracked(repo, args.rev)
    paths = input_paths(entries)

    if args.check_ninja:
        check_ninja(repo, entries, set(paths))
        return
    if args.check_worktree:
        check_worktree(repo, set(paths))
        return
    if not args.env or not args.codegen:
        ap.error("--env and --codegen are required")

    if args.rev == "HEAD":
        # The hash names the committed tree, so the work tree that is built
        # must hold exactly that.
        check_worktree(repo, set(paths))

    env = json.loads(Path(args.env).read_text())
    codegen = read_codegen(args.codegen)
    h = hashlib.sha256()
    h.update(f"aiter-build-input/{SCHEMA}\n".encode())
    for p in paths:
        mode, kind, oid = entries[p]
        h.update(f"{mode} {kind} {oid}\t{p}\n".encode())
    h.update(b"\0codegen\0")
    h.update(json.dumps(codegen, sort_keys=True, separators=(",", ":")).encode())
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
                    "codegen": codegen,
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
