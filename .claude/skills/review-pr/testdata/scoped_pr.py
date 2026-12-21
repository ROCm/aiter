# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A PR as fetch.sh leaves it for triage.py, for the tests: a git repository whose base
and head commits hold the given trees, its WORK with pr_meta.json (a replay's: git and
pr.diff compared, no GitHub list), pr.diff (fetch.sh's merge_base_diff) and base_head.txt, _scope.record's
scope.json, and triage.py's rules.txt and rules.json for it.

    python3 scoped_pr.py <dir> <path> <head text> [<path> <head text>...]
    python3 scoped_pr.py <dir> --adversarial

The first changes each path from "a" to its head text; the second is ADVERSARIAL_BASE to
ADVERSARIAL_HEAD. Prints WORK (<dir>/work); <dir> must be empty or absent.
"""

import contextlib
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys

SKILL = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL))
import _panel
import _scope

GIT = dict(
    os.environ,
    GIT_AUTHOR_NAME="t",
    GIT_AUTHOR_EMAIL="t@t",
    GIT_COMMITTER_NAME="t",
    GIT_COMMITTER_EMAIL="t@t",
)
# A symbolic link in a tree: LINK + its target.
LINK = "->"
RENAMED = "".join(f"line_{i} = {i}  # of a file the PR moves\n" for i in range(20))
# Every name and change a path-by-path reader of the PR's files has got wrong: a space,
# a non-ASCII byte, a name that is no UTF-8 (Latin-1's é, NONUTF8), a directory that
# becomes a file (x/y -> x), a rename, a deleted file, a symbolic link to a file outside
# the tree, and a .gitattributes of the PR's that would rewrite x on checkout (ident
# expands its $Id$).
NONUTF8 = b"aiter/l\xe9gacy.py".decode("utf-8", "surrogateescape")
ADVERSARIAL_BASE = {
    "x/y": "a\n",
    "old.py": "gone at head\n",
    "r1.py": RENAMED,
    "aiter/fast path.py": "a = 1\n",
    "aiter/café.py": "a = 1\n",
}
ADVERSARIAL_HEAD = {
    "x": "a file where a directory was $Id$\n",
    ".gitattributes": "x ident\n",
    "r2.py": RENAMED,
    "aiter/fast path.py": "import aiter.does_not_exist  # workaround for now\n",
    "aiter/café.py": "a = 2\n",
    NONUTF8: "import aiter.not_there_either\n",
    "link.py": LINK + "/etc/passwd",
}


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args], env=GIT, capture_output=True, check=True
    ).stdout


def write_tree(root, tree):
    """Make the working tree of `root` hold exactly `tree` (path -> text, or LINK +
    target), .git aside."""
    for entry in root.iterdir():
        if entry.name == ".git":
            continue
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()
    for path, text in tree.items():
        dst = root / path
        dst.parent.mkdir(parents=True, exist_ok=True)
        if text.startswith(LINK):
            dst.symlink_to(text[len(LINK) :])
        else:
            dst.write_text(text, encoding="utf-8")


def commit(root, tree, message):
    write_tree(root, tree)
    git(root, "add", "-A")
    git(root, "commit", "-q", "--allow-empty", "-m", message)
    return git(root, "rev-parse", "HEAD").decode().strip()


def scoped_trees(top, base_tree, head_tree):
    """WORK for a PR whose merge base holds `base_tree` and whose head `head_tree`."""
    top = pathlib.Path(top)
    root, work = top / "repo", top / "work"
    work.mkdir(parents=True)
    (work / _panel.RUN_MARK).write_text("", encoding="utf-8")  # as fetch.sh takes WORK
    git(top, "init", "-q", str(root))
    base = commit(root, base_tree, "base")
    head = commit(root, head_tree, "head")
    meta = {"number": 7, "title": "t", "baseRefOid": base, "headRefOid": head}
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (work / "review_comments.json").write_text("[]", encoding="utf-8")
    # pr.diff as fetch.sh writes it: its merge_base_diff.
    env = dict(
        GIT, WORK=str(work), PROJECT_ROOT=str(root), SKILLS_ROOT=str(SKILL.parent)
    )
    lib = str(SKILL / "_fetch_lib.sh")
    subprocess.run(
        ["bash", "-c", '. "$1"; merge_base_diff', "-", lib], env=env, check=True
    )
    (work / "base_head.txt").write_text(base + "\n", encoding="utf-8")
    (work / _scope.REVIEWS).write_text("", encoding="utf-8")  # no review yet
    _scope.record(work, root)
    rules = subprocess.run(
        [
            sys.executable,
            str(SKILL / "triage.py"),
            "rules",
            str(work / "rules.json"),
            str(work / "scope.json"),
        ],
        capture_output=True,
        check=True,
    )
    (work / "rules.txt").write_bytes(rules.stdout)
    # Whether the PR needs runtime evidence, as fetch.sh has triage.py decide it.
    validation = subprocess.run(
        [
            sys.executable,
            str(SKILL / "triage.py"),
            "validation",
            str(work / "scope.json"),
            str(work / "validation_requirement.json"),
        ],
        capture_output=True,
        check=True,
    )
    (work / "validation.txt").write_bytes(validation.stdout)
    # The rest of what fetch.sh always writes (_panel.FETCHED), which no test reads.
    for name in _panel.FETCHED:
        if not (work / name).exists():
            (work / name).parent.mkdir(parents=True, exist_ok=True)
            # The CI facts as a head with no run holds them: empty lists.
            empty = "[]" if name.startswith("ci/") else ""
            (work / name).write_text(empty, encoding="utf-8")
    # fetch.sh's own list of what it wrote, as it ends a run (a verifier's seat is it).
    wrote = sorted(p.name for p in work.iterdir() if p.is_file())
    (work / "artifacts.txt").write_text(
        "artifacts: " + " ".join(wrote) + "\n", encoding="utf-8"
    )
    return work


def scoped(top, files):
    """WORK for a PR changing each of `files` (path -> head text) from "a\\n"."""
    return scoped_trees(top, {p: "a\n" for p in files}, files)


if __name__ == "__main__":
    args = sys.argv[2:]
    adversarial = args == ["--adversarial"]
    if len(sys.argv) < 3 or (not adversarial and (not args or len(args) % 2)):
        sys.exit(__doc__)
    # _scope.record prints the Scope line; this prints WORK alone.
    with contextlib.redirect_stdout(io.StringIO()):
        if adversarial:
            work = scoped_trees(sys.argv[1], ADVERSARIAL_BASE, ADVERSARIAL_HEAD)
        else:
            work = scoped(sys.argv[1], dict(zip(args[::2], args[1::2])))
    print(work)
