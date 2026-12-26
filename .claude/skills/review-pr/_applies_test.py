# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""applies_check (_fetch_lib.sh) maps git merge-tree's exit code to applies.json and
applies.txt: 0 applies with the merged tree, 1 is STALE with no tree, and a commit git
cannot read or a missing merge base is UNKNOWN (2), never an answer."""
import json
import pathlib
import subprocess

import pytest

HERE = pathlib.Path(__file__).resolve().parent
ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.com",
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_CONFIG_NOSYSTEM": "1",
    "PATH": "/usr/local/bin:/usr/bin:/bin",
}


def git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args], env=ENV, check=True, capture_output=True, text=True
    ).stdout.strip()


def commit(repo, text):
    (repo / "a.txt").write_text(text)
    git(repo, "add", "a.txt")
    git(repo, "commit", "-q", "-m", text.strip())
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    """(repo, merge base, a base tip, a head that merges cleanly, a head that conflicts)."""
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q", "-b", "main")
    mbase = commit(r, "1\n2\n3\n")
    base = commit(r, "1\n2\nbase\n")
    git(r, "checkout", "-q", "-b", "clean", mbase)
    (r / "b.txt").write_text("new\n")
    git(r, "add", "b.txt")
    git(r, "commit", "-q", "-m", "add b")
    clean = git(r, "rev-parse", "HEAD")
    git(r, "checkout", "-q", "-b", "clash", mbase)
    clash = commit(r, "1\n2\nhead\n")
    return r, mbase, base, clean, clash


def applies(tmp_path, root, base, head, attr):
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    step = (
        f". {HERE / '_fetch_lib.sh'}\n"
        f"WORK={work} PROJECT_ROOT={root} BASE_SHA={base} HEAD_SHA={head} ATTR_SOURCE={attr}\n"
        "applies_check\n"
    )
    out = subprocess.run(
        ["bash", "-c", step], env=ENV, check=True, capture_output=True, text=True
    ).stdout
    return json.loads((work / "applies.json").read_text()), out


def test_a_clean_merge_applies_with_its_tree(tmp_path, repo):
    r, mbase, base, clean, _ = repo
    facts, out = applies(tmp_path, r, base, clean, mbase)
    assert facts["applies"] is True and facts["git_rc"] == 0
    assert git(r, "cat-file", "-t", facts["merged_tree"]) == "tree"
    assert out.startswith("APPLIES:")


def test_a_conflict_is_stale_with_no_tree(tmp_path, repo):
    r, mbase, base, _, clash = repo
    facts, out = applies(tmp_path, r, base, clash, mbase)
    assert facts == {
        "base": base, "head": clash, "applies": False, "git_rc": 1, "merged_tree": None
    }
    assert out.startswith("STALE:") and "a.txt" in out


def test_a_commit_git_cannot_read_is_no_answer(tmp_path, repo):
    r, mbase, base, _, _ = repo
    facts, out = applies(tmp_path, r, base, "0" * 40, mbase)
    assert facts["applies"] is None and facts["git_rc"] == 2 and facts["merged_tree"] is None
    assert out.startswith("UNKNOWN:")


def test_no_merge_base_is_no_answer(tmp_path, repo):
    r, _, base, clean, _ = repo
    facts, out = applies(tmp_path, r, base, clean, "")
    assert facts["applies"] is None and facts["git_rc"] == 2
    assert out.startswith("UNKNOWN:")


@pytest.mark.parametrize("where", ["global", "clone"])
def test_an_attributes_file_outside_the_merge_base_changes_nothing(tmp_path, repo, where):
    """core.attributesFile, the user's or the clone's, is not the merge base's
    .gitattributes: its `merge=union` does not make a conflicting PR apply."""
    r, mbase, base, _, clash = repo
    attrs = tmp_path / "attributes"
    attrs.write_text("a.txt merge=union\n")
    env = dict(ENV)
    if where == "global":
        cfg = tmp_path / "gitconfig"
        cfg.write_text(f"[core]\n\tattributesFile = {attrs}\n")
        env["GIT_CONFIG_GLOBAL"] = str(cfg)
    else:
        git(r, "config", "core.attributesFile", str(attrs))
    work = tmp_path / "work"
    work.mkdir()
    step = (
        f". {HERE / '_fetch_lib.sh'}\n"
        f"WORK={work} PROJECT_ROOT={r} BASE_SHA={base} HEAD_SHA={clash} ATTR_SOURCE={mbase}\n"
        "applies_check\n"
    )
    subprocess.run(["bash", "-c", step], env=env, check=True, capture_output=True, text=True)
    facts = json.loads((work / "applies.json").read_text())
    assert facts["applies"] is False and facts["git_rc"] == 1


def test_a_callers_git_dir_does_not_move_the_check(tmp_path, repo):
    """A GIT_DIR the caller exported names another repository; applies_check still
    answers for the project's (a conflict, rc 1), not git's 128 for the other one."""
    r, mbase, base, _, clash = repo
    other = tmp_path / "other"
    other.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    step = (
        f". {HERE / '_fetch_lib.sh'}\n"
        f"WORK={work} PROJECT_ROOT={r} BASE_SHA={base} HEAD_SHA={clash} ATTR_SOURCE={mbase}\n"
        "applies_check\n"
    )
    env = dict(ENV, GIT_DIR=str(other))
    subprocess.run(["bash", "-c", step], env=env, check=True, capture_output=True, text=True)
    facts = json.loads((work / "applies.json").read_text())
    assert facts["applies"] is False and facts["git_rc"] == 1


def test_a_callers_git_dir_does_not_lose_the_merged_tree(tmp_path, repo):
    """With GIT_DIR exported to another repository, a clean merge still applies and
    keeps merge-tree's tree: the tree-type check runs in the project, too."""
    r, mbase, base, clean, _ = repo
    other = tmp_path / "other"
    other.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    step = (
        f". {HERE / '_fetch_lib.sh'}\n"
        f"WORK={work} PROJECT_ROOT={r} BASE_SHA={base} HEAD_SHA={clean} ATTR_SOURCE={mbase}\n"
        "applies_check\n"
    )
    env = dict(ENV, GIT_DIR=str(other))
    subprocess.run(["bash", "-c", step], env=env, check=True, capture_output=True, text=True)
    facts = json.loads((work / "applies.json").read_text())
    want = git(r, "merge-tree", "--write-tree", base, clean).splitlines()[0]
    assert facts["applies"] is True and facts["merged_tree"] == want


def test_the_merged_tree_needs_no_gnu_head(tmp_path, repo):
    """A `head` that knows no -z (BSD's, macOS's) changes nothing: the merged tree is
    read by bash itself."""
    r, mbase, base, clean, _ = repo
    shim = tmp_path / "bin"
    shim.mkdir()
    (shim / "head").write_text("#!/bin/sh\necho 'head: illegal option -- z' >&2\nexit 1\n")
    (shim / "head").chmod(0o755)
    work = tmp_path / "work"
    work.mkdir()
    step = (
        f". {HERE / '_fetch_lib.sh'}\n"
        f"WORK={work} PROJECT_ROOT={r} BASE_SHA={base} HEAD_SHA={clean} ATTR_SOURCE={mbase}\n"
        "applies_check\n"
    )
    env = dict(ENV, PATH=f"{shim}:{ENV['PATH']}")
    subprocess.run(["bash", "-c", step], env=env, check=True, capture_output=True, text=True)
    facts = json.loads((work / "applies.json").read_text())
    want = git(r, "merge-tree", "--write-tree", base, clean).splitlines()[0]
    assert facts["applies"] is True and facts["merged_tree"] == want


def test_git_attr_pins_what_scope_pins():
    """_fetch_lib.sh's git_attr pins the clone's config as _scope.PINNED_CONFIG does."""
    import os
    import re
    import sys

    sys.path.insert(0, str(HERE))
    import _scope

    text = (HERE / "_fetch_lib.sh").read_text()
    block = re.search(r"GIT_ATTR_PINNED=\((.*?)\)", text, re.S)[1].split()
    want = [a.replace(os.devnull, "/dev/null") for a in _scope.PINNED_CONFIG]
    assert block == want
