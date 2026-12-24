# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The Scope line fetch.sh records, on a real git repository: a PR that modifies,
adds, removes, renames and changes a binary file, against GitHub file rows written by
hand; and the round it is, and what the last round left open, from the reviews posted
on it."""

import json
import os
import pathlib
import subprocess
import sys
import zlib

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _panel
import _scope

ENV = dict(
    os.environ,
    GIT_AUTHOR_NAME="t",
    GIT_AUTHOR_EMAIL="t@t",
    GIT_COMMITTER_NAME="t",
    GIT_COMMITTER_EMAIL="t@t",
)
MOVED = "".join(f"line {i}\n" for i in range(40))


# gh_login itself, before any test replaces it.
GH_LOGIN = _scope.gh_login


@pytest.fixture(autouse=True)
def reviewer_login(monkeypatch):
    """gh's login is "me", so no test asks gh for it."""
    monkeypatch.setattr(_scope, "gh_login", lambda: "me")


def test_no_round_is_counted_when_gh_cannot_name_the_login(tmp_path, monkeypatch):
    """No gh on PATH: ScopeError, never a login of nobody (every round 1)."""
    monkeypatch.setenv("PATH", str(tmp_path))
    GH_LOGIN.cache_clear()
    try:
        with pytest.raises(_scope.ScopeError, match="cannot name the reviewer's login"):
            GH_LOGIN()
    finally:
        GH_LOGIN.cache_clear()


def test_no_round_is_counted_when_gh_names_no_login(tmp_path, monkeypatch):
    """gh answers `api user` with nothing and exits 0: ScopeError, never an empty login
    (no review is the reviewer's, so every round would read as round 1)."""
    gh = tmp_path / "gh"
    gh.write_text("#!/bin/sh\nexit 0\n")
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ.get('PATH', '')}")
    GH_LOGIN.cache_clear()
    try:
        with pytest.raises(_scope.ScopeError, match="gh named no login for the reviewer"):
            GH_LOGIN()
    finally:
        GH_LOGIN.cache_clear()


# What GitHub's pulls/N/files says for the head the fixture builds.
def run(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args],
        env=ENV,
        capture_output=True,
        check=True,
    ).stdout


def commit(root, files, gone=()):
    for name, data in files.items():
        (root / name).write_bytes(data.encode() if isinstance(data, str) else data)
    for name in gone:
        run(root, "rm", "-q", name)
    run(root, "add", "-A")
    run(root, "commit", "-q", "-m", "c")
    return run(root, "rev-parse", "HEAD").decode().strip()


@pytest.fixture
def pr(tmp_path, monkeypatch):
    root, work = tmp_path / "repo", tmp_path / "work"
    root.mkdir()
    work.mkdir()
    run(root, "init", "-q")
    base = commit(
        root,
        {"a.py": "x = 1\n", "gone.py": "y\n", "old.txt": MOVED, "logo.bin": b"\0a"},
    )
    run(root, "mv", "old.txt", "moved.txt")
    head = commit(
        root,
        {"a.py": "x = 2\n", "new.py": "1\n2\n", "moved.txt": MOVED + "end\n"},
        gone=("gone.py",),
    )
    (root / "logo.bin").write_bytes(b"\0b")
    head = commit(root, {})
    meta = {
        "number": 7,
        "baseRefOid": base,
        "headRefOid": head,
        "author": {"login": "dev"},
    }
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (work / "pr.diff").write_bytes(run(root, "diff", "-M", base, head))
    (work / _scope.REVIEWS).write_text("", encoding="utf-8")  # no review yet
    return root, work


def scope(root, work):
    """(the Scope line, whether it is whole) as record writes them into scope.json."""
    _scope.record(work, root)
    kept = json.loads((work / _scope.RECORD).read_text(encoding="utf-8"))
    return kept["line"], kept["whole"]


def test_the_whole_diff_passes_and_the_script_writes_the_scope_line(pr):
    root, work = pr
    line, whole = scope(root, work)
    assert whole is True
    assert line.startswith("Scope: full -- PR #7 round 1, the whole diff; at head ")
    assert line.endswith(": 5 files +4 -2")


def test_head_images_without_a_file_list_is_not_a_write_error(pr):
    """No list from git is NO_FILES, an exit of its own, so fetch.sh goes on without
    head images; a write that fails is an error nothing catches (exit 1), and the fetch
    stops on it (_fetch_lib.sh head_images)."""
    root, work = pr
    scope(root, work)
    dest = work / "head"
    blocked = work / "blocked"
    blocked.write_text("", encoding="utf-8")
    with pytest.raises(OSError):
        _scope.main(["head-images", str(work), str(blocked)])
    assert _scope.main(["head-images", str(work), str(dest)]) == 0
    kept = json.loads((work / _scope.RECORD).read_text(encoding="utf-8"))
    (work / _scope.RECORD).write_text(json.dumps(dict(kept, files=None)), "utf-8")
    assert _scope.main(["head-images", str(work), str(dest)]) == _scope.NO_FILES != 1


def test_head_images_passes_over_a_submodule_pin(pr):
    """A PR that bumps a submodule pin lists its gitlink among its files: no blob to
    write, so head-images writes nothing for it and goes on (exit 0)."""
    root, work = pr
    scope(root, work)

    def g(*args, stdin=None):
        return subprocess.run(
            ["git", "-C", str(root), *args], input=stdin, check=True, capture_output=True
        ).stdout.decode().strip()

    tree = g("mktree", stdin=f"160000 commit {'1' * 40}\tsub\n".encode())
    head = g("-c", "user.name=t", "-c", "user.email=t@t", "commit-tree", tree, "-m", "pin")
    kept = json.loads((work / _scope.RECORD).read_text(encoding="utf-8"))
    pin = {"status": "M", "additions": 1, "deletions": 1, "from": None}
    kept.update(head=head, files={"sub": pin})
    (work / _scope.RECORD).write_text(json.dumps(kept), "utf-8")
    dest = work / "head"
    assert _scope.main(["head-images", str(work), str(dest)]) == 0
    assert not (dest / "sub").exists()


def test_scope_json_carries_gits_file_list(pr):
    """The run's one list of the PR's files: git's, status and counts, as triage.py
    and _panel.py read it; None when git cannot name them."""
    root, work = pr
    scope(root, work)
    kept = json.loads((work / _scope.RECORD).read_text(encoding="utf-8"))
    source = {"moved.txt": "old.txt"}
    assert kept["files"] == {
        p: dict(zip(("status", "additions", "deletions", "binary"), v))
        | {"from": source.get(p)}
        # Each of its paths' attribute: a rename's source's too.
        | {"review-depth": {q: "unspecified" for q in (p, source.get(p)) if q}}
        for p, v in {
            "a.py": ("M", 1, 1, False),
            "gone.py": ("D", 0, 1, False),
            "logo.bin": ("M", 0, 0, True),
            "moved.txt": ("R", 1, 0, False),
            "new.py": ("A", 2, 0, False),
        }.items()
    }
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    assert kept["head"] == meta["headRefOid"] and kept["merge_base"]
    # A head git does not have: unverified, and no file list.
    meta["headRefOid"] = "f" * 40
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    line, whole = scope(root, work)
    assert whole is False and line.startswith("Scope: unverified")
    kept = json.loads((work / _scope.RECORD).read_text(encoding="utf-8"))
    assert kept["files"] is None and kept["head"] is None


def test_changes_reads_raw_and_numstat_records_of_one_diff():
    """`git diff --raw --numstat -z`: a raw record per path (a rename's with its two
    paths, the first its source), then a numstat record per path; a path in one part
    alone, or in two raw records, is refused."""
    raw = (
        b":100644 100644 aaaaaaa bbbbbbb M\x00a.py\x00"
        b":100644 100644 ccccccc ddddddd R087\x00old.txt\x00new.txt\x00"
        b":100644 000000 eeeeeee 0000000 D\x00gone.py\x00"
        b"1\t2\ta.py\x003\t0\t\x00old.txt\x00new.txt\x000\t1\tgone.py\x00"
    )
    want = {
        "a.py": ("M", 1, 2, False, None),
        "new.txt": ("R", 3, 0, False, "old.txt"),
        "gone.py": ("D", 0, 1, False, None),
    }
    assert _scope.changes(raw) == want
    with pytest.raises(_scope.ScopeError):
        _scope.changes(raw.replace(b"0\t1\tgone.py\x00", b""))
    twice = b":100644 100644 aaaaaaa bbbbbbb M\x00a.py\x00" * 2 + b"1\t2\ta.py\x00"
    with pytest.raises(_scope.ScopeError):
        _scope.changes(twice)


# Configuration a runner's git might carry, in its global file or the clone's own: none
# of it may change the lists scope.json and pr.diff are built from.
ADVERSARIAL_CONFIG = {
    "diff.renames": "copies",
    "diff.noprefix": "true",
    "diff.mnemonicPrefix": "true",
    "diff.relative": "true",
    "diff.external": "false",
    "diff.algorithm": "patience",
    "diff.ignoreSubmodules": "all",
    "diff.submodule": "log",
    "diff.context": "0",
    "diff.interHunkContext": "9",
    "color.diff": "always",
    "color.ui": "always",
    "core.quotePath": "false",
    "core.abbrev": "40",
    "diff.suppressBlankEmpty": "true",
    "diff.renameLimit": "1",
    "core.bigFileThreshold": "1",
    "diff.indentHeuristic": "false",
    "core.autocrlf": "true",
    "core.symlinks": "false",
    "status.renames": "false",
}


@pytest.mark.parametrize("where", ["none", "repo", "global"])
def test_type_changes_and_a_mode_change_are_whole_under_any_config(
    tmp_path, monkeypatch, where
):
    """A file made a link, a link made a file, a file made a submodule, a mode-only
    change: git's list (status T, counts from one record), pr.diff as fetch.sh makes it
    (_scope.pr_diff) read back by git apply, and GitHub's rows agree, under an adversarial
    diff.* / core.* config in the clone or the global file."""
    root, work = tmp_path / "repo", tmp_path / "work"
    root.mkdir()
    work.mkdir()
    run(root, "init", "-q")
    (root / "l").symlink_to("tgt")
    base = commit(
        root,
        {"s": "x\n", "sub": "y\n", "m.sh": "m\n", "f.txt": "a\n", "é.txt": "x\n\ny\n"},
    )
    (root / "s").unlink()
    (root / "s").symlink_to("target")
    (root / "l").unlink()
    (root / "m.sh").chmod(0o755)
    commit(root, {"l": "now a file\n", "f.txt": "a\nb\n", "é.txt": "x\n\nz\n"})
    run(root, "rm", "-q", "sub")
    run(root, "update-index", "--add", "--cacheinfo", f"160000,{base},sub")
    run(root, "commit", "-q", "-m", "sub")
    head = run(root, "rev-parse", "HEAD").decode().strip()
    meta = {"number": 7, "baseRefOid": base, "headRefOid": head}
    clean = _scope.pr_diff(root, meta)
    if where == "repo":
        for key, value in ADVERSARIAL_CONFIG.items():
            run(root, "config", key, value)
    elif where == "global":
        cfg = tmp_path / "gitconfig"
        cfg.write_text(
            "".join(
                f"[{k.split('.')[0]}]\n\t{k.split('.')[1]} = {v}\n"
                for k, v in ADVERSARIAL_CONFIG.items()
            )
        )
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(cfg))
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (work / "pr.diff").write_bytes(_scope.pr_diff(root, meta))
    # The reviewer reads the same bytes under any config: its context, no color, a
    # non-ASCII path quoted, abbreviated blob ids, a blank context line as a space.
    assert (work / "pr.diff").read_bytes() == clean
    assert b"\x1b[" not in clean and b"\n a\n" in clean
    assert b'"a/\\303\\251.txt"' in clean and b"\n x\n \n-y\n" in clean
    assert len(clean.split(b"\nindex ")[1].split(b"..")[0]) < 40
    want = {
        "f.txt": ("M", 1, 0),
        "é.txt": ("M", 1, 1),
        "l": ("T", 1, 1),
        "m.sh": ("M", 0, 0),
        "s": ("T", 1, 1),
        "sub": ("T", 1, 1),
    }
    (work / _scope.REVIEWS).write_text("", encoding="utf-8")
    line, whole = scope(root, work)
    assert whole is True, line
    kept = json.loads((work / _scope.RECORD).read_text(encoding="utf-8"))
    got = {
        p: (f["status"], f["additions"], f["deletions"])
        for p, f in kept["files"].items()
    }
    assert got == want


@pytest.mark.parametrize(
    "state",
    ["diff.default.binary", "diff.python.xfuncname", "info/attributes"],
)
def test_clone_state_no_config_can_unset_stops_the_diff(pr, state):
    """A diff driver's binary or function-name key in the clone's config, or an
    info/attributes of its own, changes git's diff and cannot be pinned: pr.diff and
    the file list are not made under it. The clone's core.attributesFile is pinned."""
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    clean = _scope.pr_diff(root, meta)
    own = root / "own_attributes"
    own.write_text("* -diff\n")
    run(root, "config", "core.attributesFile", str(own))
    assert _scope.pr_diff(root, meta) == clean
    if state == "info/attributes":
        (root / ".git" / "info").mkdir(exist_ok=True)
        (root / ".git" / "info" / "attributes").write_text("# a comment\n*.py -diff\n")
    else:
        run(root, "config", state, "true")
    with pytest.raises(_scope.ScopeError, match="clone"):
        _scope.pr_diff(root, meta)


def review(head, body, user="me", at="2026-12-01T00:00:00Z"):
    """A row of reviews.jsonl as fetch.sh saves it from GraphQL, never edited."""
    return {
        "user": user,
        "commit_id": head,
        "submitted_at": at,
        "body": body,
        "last_edited_at": None,
        "editor": None,
    }


def open_finding(fid, **fields):
    """One open finding as a gate carries it (_panel.CARRIED), `fields` over it."""
    row = {
        "id": fid,
        "file": "a.py",
        "side": "head",
        "line": 1,
        "sev": "warn",
        "class": "K3",
        "basis": "verified",
        "problem": "a.py drops the guard.",
        "action": "Author must restore the guard.",
        "shown": True,
    }
    return dict(row, **fields)


def posted(head, ids, at="2026-12-01T00:00:00Z", user="me", rnd=1, base="b" * 40):
    """A review this skill posted at `head`, its block round `rnd` carrying `ids` open,
    its base-side lines at `base`."""
    carry = {
        "pr": 7,
        "head": head,
        "base": base,
        "round": rnd,
        "open": [open_finding(i) for i in ids],
    }
    return review(head, "Review: x\n\n" + _panel.carry_line(carry), user=user, at=at)


def post(work, *rows):
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (work / _scope.REVIEWS).write_text(text, encoding="utf-8")


def rebased(root, work):
    """Post a round-1 review at the fixture's head, then amend it: a new head."""
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    old, base = meta["headRefOid"], meta["baseRefOid"]
    head = commit(root, {"a.py": "x = 3\n"})
    (work / "pr.diff").write_bytes(run(root, "diff", "-M", base, head))
    post(work, posted(old, ["r1.1.1"]))
    meta.update(headRefOid=head)
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return old, head


def test_a_later_head_reviews_the_whole_diff_with_its_range_diff(pr):
    """A later round reviews the whole diff again, naming what changed since the last
    reviewed head: range_diff.txt beside it."""
    root, work = pr
    old, head = rebased(root, work)
    line, whole = scope(root, work)
    assert whole is True
    assert line.startswith(
        f"Scope: full -- PR #7 round 2, the whole diff, changed since {old[:12]} "
        f"(git range-diff "
    )
    assert f"..{head[:12]})" in line
    assert (work / _scope.RANGE_DIFF).read_bytes()
    assert "delta" not in json.loads((work / _scope.RECORD).read_text())
    prior = [json.loads(x) for x in (work / "prior.jsonl").read_text().splitlines()]
    # The new head rewrote the open finding's line: it is where it was, `changed`.
    assert prior == [open_finding("r1.1.1", changed=True)]


def follow(root, work, old, new, **fields):
    """An open finding (open_finding, `fields` over it) followed from `old` to `new`."""
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    source = _scope.attr_source(root, meta)
    return _scope.followed(root, source, old, new, open_finding("r1.1.1", **fields))


@pytest.mark.parametrize(
    "lines, line, want",
    [
        # Two lines added above it: it moves down two, unchanged.
        ({1: "a\nb\nline 1"}, 2, {"line": 4}),
        # Its own line rewritten: at the hunk's start, changed.
        ({5: "five"}, 5, {"line": 5, "changed": True}),
        # A line below it changed: where it was.
        ({30: "thirty"}, 6, {"line": 6}),
        # Three lines above it removed: it moves up three.
        ({1: "", 2: "", 3: ""}, 10, {"line": 7}),
    ],
    ids=["added-above", "own-line", "below", "removed-above"],
)
def test_an_open_finding_is_followed_to_the_new_head(pr, lines, line, want):
    """A block's line is at the head it was posted on: the next round reads it where
    git's diff of the two heads moves it, `changed` only where a hunk holds it."""
    root, work = pr
    old = run(root, "rev-parse", "HEAD").decode().strip()
    text = [f"line {i}" for i in range(40)]
    for n, new in sorted(lines.items(), reverse=True):
        text[n - 1 : n] = [new] if new else []
    new_head = commit(root, {"moved.txt": "\n".join(text) + "\nend\n"})
    got = follow(root, work, old, new_head, file="moved.txt", line=line)
    assert {k: got[k] for k in want} == want
    assert "changed" in got if want.get("changed") else "changed" not in got


ROWS = "".join(f"row {i}\n" for i in range(1, 11))


@pytest.mark.parametrize(
    "new, line, want",
    [
        ("\0" + "new\n" * 5 + ROWS, 8, (13, False)),
        ("\0" + ROWS.replace("row 3\n", "ROW THREE\n"), 3, (3, True)),
    ],
    ids=["moved", "own-line"],
)
def test_a_file_git_reads_as_binary_is_followed_by_its_lines(pr, new, line, want):
    """A file git calls binary (a NUL) still has lines: it is followed as text."""
    root, work = pr
    old = commit(root, {"data.txt": "\0" + ROWS})
    head = commit(root, {"data.txt": new})
    got = follow(root, work, old, head, file="data.txt", line=line)
    assert (got["line"], "changed" in got) == want


@pytest.mark.parametrize("name", ["f[12].txt", "f*.txt"])
def test_a_path_is_followed_literally_never_as_a_pattern(pr, name):
    """A finding's path is literal: another file it would match as a pattern moving
    or changing moves nothing of it."""
    root, work = pr
    body = "".join(f"l{i}\n" for i in range(1, 11))
    old = commit(root, {name: body, "f1.txt": body})
    head = commit(root, {"f1.txt": "a\nb\nc\n" + body.replace("l5\n", "L5\n")})
    got = follow(root, work, old, head, file=name, line=5)
    assert (got["file"], got["line"], "changed" in got) == (name, 5, False)


@pytest.mark.parametrize(
    "dest, before, after",
    [("tool.sh", None, "tool/a"), ("b", "b/x", None)],
    ids=["old-name-a-directory-at-new", "new-name-a-directory-at-old"],
)
def test_a_file_is_followed_apart_from_a_directory_of_its_name(pr, dest, before, after):
    """A file renamed where a directory of its old or new name is added or removed:
    the files under that directory move nothing of it."""
    root, work = pr
    body = "".join(f"l{i}\n" for i in range(1, 21))
    if before:
        (root / before).parent.mkdir()
        (root / before).write_text("1\n2\n3\n")
    old = commit(root, {"tool": body})
    if before:
        run(root, "rm", "-q", "-r", str(pathlib.Path(before).parent))
    run(root, "mv", "tool", dest)
    if after:
        (root / after).parent.mkdir()
        (root / after).write_text("1\n2\n3\n4\n5\n")
    head = commit(root, {dest: "top\n" + body})
    got = follow(root, work, old, head, file="tool", line=10)
    assert (got["file"], got["line"], "changed" in got) == (dest, 11, False)


def test_a_file_moved_into_a_directory_of_its_own_name_is_followed(pr):
    """`tool` moved to `tool/x`, a line added at its top: the finding moves with it,
    one line down, unchanged."""
    root, work = pr
    body = "".join(f"l{i}\n" for i in range(1, 21))
    old = commit(root, {"tool": body})
    run(root, "rm", "-q", "tool")
    (root / "tool").mkdir()
    head = commit(root, {"tool/x": "top\n" + body})
    got = follow(root, work, old, head, file="tool", line=10)
    assert (got["file"], got["line"], "changed" in got) == ("tool/x", 11, False)


def test_a_file_named_after_a_commit_id_in_the_checkout_changes_nothing(pr):
    """The PR's checkout holds a file named after the old head's id and one after a
    blob's: git reads both as objects, never as paths, so the line is followed."""
    root, work = pr
    body = "".join(f"l{i}\n" for i in range(1, 21))
    old = commit(root, {"t.py": body})
    head = commit(root, {"t.py": "top\n" + body})
    blob = run(root, "rev-parse", f"{old}:t.py").decode().strip()
    for name in (old, blob):
        (root / name).write_text("")
    got = follow(root, work, old, head, file="t.py", line=10)
    assert (got["file"], got["line"], "changed" in got) == ("t.py", 11, False)


@pytest.mark.parametrize("heuristic", ["true", "false"])
def test_where_a_line_is_followed_is_not_the_clones_indent_heuristic(pr, heuristic):
    """A hunk of repeated lines starts where git's indent heuristic puts it, which
    the clone's config could move: pinned, the line lands at one place in any clone."""
    root, work = pr
    old = commit(root, {"t.py": "x\n  a\n  b\nx\n  a\n  b\nx\n"})
    head = commit(root, {"t.py": "x\n  a\n  b\nx\n"})
    run(root, "config", "diff.indentHeuristic", heuristic)
    got = follow(root, work, old, head, file="t.py", line=2)
    assert (got["line"], "changed" in got) == (1, True)


@pytest.mark.parametrize(
    "fields, reason",
    [
        ({"round": None}, "its block names no round"),
        ({"round": 0}, "its block's round is no round number"),
        ({"base": None}, "its block names no base tip"),
        ({"base": "B" * 40}, "its block's base tip is no full commit id"),
        ({"pr": 8}, "its block is not this PR's"),
        ({"head": "c" * 40}, "its block does not name the head it was posted on"),
    ],
)
def test_a_block_that_is_no_gates_names_why(fields, reason):
    """Each way a block can fail is named for what it is: a missing field apart from
    one of the wrong form, and only a missing base tip as an older card's."""
    head = "a" * 40
    data = _panel.carried(posted(head, ["r1.1.1"])["body"])
    data = {k: v for k, v in dict(data, **fields).items() if v is not None}
    body = "Review: x\n\n" + _panel.carry_line(data)
    assert _scope.block_problem(review(head, body), {"number": 7}).startswith(reason)


def test_a_line_on_a_file_made_a_link_is_changed_not_followed_into_its_text(pr):
    """A file the head makes a symbolic link has no lines of code there: the finding
    is changed where it was, never moved onto the link's target text."""
    root, work = pr
    old = commit(root, {"t.py": "".join(f"l{i}\n" for i in range(1, 21))})
    run(root, "rm", "-q", "t.py")
    (root / "t.py").symlink_to("elsewhere.py")
    head = commit(root, {})
    got = follow(root, work, old, head, file="t.py", line=10)
    assert (got["file"], got["line"], got.get("changed")) == ("t.py", 10, True)


@pytest.mark.parametrize("path", ["d/", "d/.", "./d/only", "d//only", "d"])
def test_a_tree_entry_is_the_path_itself_never_a_child_of_it(pr, path):
    """A directory holding one file: a path naming the directory, or the file by a
    name the tree does not list, is never that file's blob."""
    root, _ = pr
    (root / "d").mkdir()
    rev = commit(root, {"d/only": "x\n"})
    found = _scope.entry(root, rev, path)
    assert found is None or found[1] == "tree", found
    assert _scope.blob(root, rev, path) is None


def test_a_block_whose_json_does_not_parse_is_named_so():
    """A marker followed by no JSON object is a block that does not parse, never a
    review that holds none."""
    body = f"Review: x\n\n{_panel.CARRY}{{not json{_panel.CARRY_END}"
    why = _scope.block_problem(review("a" * 40, body), {"number": 7})
    assert why == "its block does not parse as one the gate writes"


def test_a_rename_is_followed_whatever_the_clones_rename_limit(pr):
    """Rename detection past the clone's diff.renameLimit (kept by _panel.git) is
    git's default: a file among several renamed is followed to its new name."""
    root, work = pr
    files = {f"m{i}.txt": "".join(f"m{i} {j}\n" for j in range(30)) for i in range(3)}
    old = commit(root, files)
    for i in range(3):
        run(root, "mv", f"m{i}.txt", f"n{i}.txt")
    head = commit(root, {f"n{i}.txt": "top\n" + files[f"m{i}.txt"] for i in range(3)})
    run(root, "config", "diff.renameLimit", "1")
    got = follow(root, work, old, head, file="m0.txt", line=5)
    assert (got["file"], got["line"], "changed" in got) == ("n0.txt", 6, False)


def test_a_last_reviewed_head_git_cannot_read_stops_the_run(pr):
    """A head git holds but cannot read (a corrupt object) is not gone: no answer,
    and the run stops rather than widening to the whole diff."""
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    run(root, "checkout", "-q", "--detach", meta["baseRefOid"])
    old = commit(root, {"a.py": "x = 9\n"})
    run(root, "checkout", "-q", meta["headRefOid"])
    post(work, posted(old, ["r1.1.1"]))
    loose = root / ".git" / "objects" / old[:2] / old[2:]
    loose.chmod(0o644)
    loose.write_bytes(zlib.compress(zlib.decompress(loose.read_bytes()))[:12])
    assert _scope.record(work, root) == 3


def test_an_open_finding_follows_a_rename_and_a_deletion(pr):
    """A file git renames is followed to its new name; one it deletes is where it was,
    changed; a finding at a head git does not hold is changed."""
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    base, head = meta["baseRefOid"], meta["headRefOid"]
    renamed = follow(root, work, base, head, file="old.txt", line=3)
    assert (renamed["file"], renamed["line"], "changed" in renamed) == (
        "moved.txt",
        3,
        False,
    )
    deleted = follow(root, work, base, head, file="gone.py", line=1)
    assert (deleted["file"], deleted["changed"]) == ("gone.py", True)
    gone = follow(root, work, "e" * 40, head, file="a.py", line=1)
    assert gone["changed"] is True and gone["line"] == 1


def test_a_base_side_finding_is_followed_from_its_blocks_base_tip(pr):
    """A base-side line is at the base tip its block names: the next round follows it
    to this run's base tip, a head-side one to this head."""
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    base = meta["baseRefOid"]
    run(root, "checkout", "-q", "--detach", base)
    tip = commit(root, {"old.txt": "new\n" + MOVED})
    run(root, "checkout", "-q", meta["headRefOid"])
    row = open_finding("r1.1.1", file="old.txt", side="base", line=5)
    review_row = posted(meta["headRefOid"], [], base=base)
    data = _panel.carried(review_row["body"])
    data["open"] = [row]
    review_row["body"] = "Review: x\n\n" + _panel.carry_line(data)
    prior = _scope.prior_here(root, meta, [review_row], tip)
    assert [(p["file"], p["line"], "changed" in p) for p in prior] == [
        ("old.txt", 6, False)
    ]


def test_the_round_fetches_the_base_tip_the_newest_block_names(pr):
    """fetch.sh fetches every commit the round reads: the newest block's base tip
    among them, which its base-side lines are followed from."""
    _, work = pr
    (work / "base_head.txt").write_text("a" * 40 + "\n", encoding="utf-8")
    post(work, posted("c" * 40, ["r1.1.1"], base="d" * 40))
    got = _scope.round_commits(work)
    assert {"a" * 40, "c" * 40, "d" * 40} <= set(got)


def test_a_block_naming_no_base_tip_is_no_block(pr):
    """A block's base-side lines are at the base tip it names: one naming none carries
    nothing a later round could place, and is no block."""
    _, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    row = posted("c" * 40, ["r1.1.1"])
    data = _panel.carried(row["body"])
    del data["base"]
    row["body"] = "Review: x\n\n" + _panel.carry_line(data)
    assert _scope.block(row, meta) is None


def test_only_this_skills_own_reviews_are_rounds(pr):
    """Not the author, not another account carrying a block, not a review without a
    block; the newest of this skill's cards decides. A newest card at this head never
    reaches the round: the run stops on it (card_at_head)."""
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    b, c, d = "b" * 40, "c" * 40, "d" * 40
    rows = [
        review(b, "x", user="dev"),
        posted(b, ["r1.1.9"], user="maint", at="2026-12-01T01:00:00Z"),
        posted(c, ["r1.1.8"], user="other", at="2026-12-01T02:00:00Z"),
        posted(d, ["r1.1.1"], at="2026-12-01T03:00:00Z"),
        posted(d, ["r1.1.1"], at="2026-12-01T04:00:00Z"),
    ]
    info = _scope.round_of(meta, rows, root)
    assert info["round"] == 2 and info["old_head"] == d
    assert _scope.prior_open(meta, rows) == [open_finding("r1.1.1")]
    at_head = posted(meta["headRefOid"], ["r2.1.1"], at="2026-12-01T05:00:00Z")
    assert _scope.card_at_head(meta, [*rows, at_head])[0] is at_head


def test_a_maintainers_review_with_a_forged_block_is_not_a_round(pr):
    """A block is text anyone can type: a member's review carrying a valid one, newer
    than the reviewer's, neither adds a round nor replaces the open findings the
    reviewer carried -- nor empties them."""
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    b, c = "b" * 40, "c" * 40
    rows = [
        posted(b, ["r1.1.1"]),
        posted(c, [], at="2026-12-01T01:00:00Z", user="maint"),
    ]
    info = _scope.round_of(meta, rows, root)
    assert info["round"] == 2 and info["old_head"] == b and "reset" not in info
    assert _scope.prior_open(meta, rows) == [open_finding("r1.1.1")]


def test_the_reviewers_own_login_is_the_one_trusted(pr, monkeypatch):
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    rows = [posted("b" * 40, ["r1.1.1"]), posted("c" * 40, ["r1.1.2"], user="New-Me")]
    monkeypatch.setattr(_scope, "gh_login", lambda: "new-me")
    assert _scope.round_of(meta, rows, root)["old_head"] == "c" * 40
    assert _scope.prior_open(meta, rows) == [open_finding("r1.1.2")]


def test_the_open_findings_are_the_newest_blocks_in_time_order(pr):
    root, work = pr
    old = posted("b" * 40, ["r1.1.1"], at="2026-12-01T00:00:00Z")
    new = posted("c" * 40, ["r2.1.1", "r2.1.2"], at="2026-12-02T00:00:00Z")
    post(work, new, old)  # the API's order is not trusted
    _scope.record(work, root)
    prior = [json.loads(x) for x in (work / "prior.jsonl").read_text().splitlines()]
    assert [f["id"] for f in prior] == ["r2.1.1", "r2.1.2"]


def test_an_earlier_gates_block_without_shown_is_read(pr):
    """A block an earlier gate wrote holds no `shown`: it showed all it carried, and
    its open findings are read as shown."""
    _, work = pr
    new = posted("c" * 40, ["r2.1.1"], at="2026-12-02T00:00:00Z")
    body = _panel.carried(new["body"])
    body["open"] = [{k: v for k, v in f.items() if k != "shown"} for f in body["open"]]
    new["body"] = _panel.carry_line(body)
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    assert [f["id"] for f in _scope.prior_open(meta, [new])] == ["r2.1.1"]


@pytest.mark.parametrize(
    "row", [{"file": "a.py"}, open_finding("r2.1.3", sev="huge")], ids=["no-id", "sev"]
)
def test_a_block_carrying_a_finding_no_gate_carries_is_no_block(pr, row):
    """A block holding one open finding no gate could have carried (_panel
    .carried_problem) is no block: the newest card's open findings are none, and the
    round is counted as after a card whose block was stripped, never half a list."""
    _, work = pr
    new = posted("c" * 40, ["r2.1.1"], at="2026-12-02T00:00:00Z")
    body = _panel.carried(new["body"])
    body["open"].append(row)
    new["body"] = _panel.carry_line(body)
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    assert _scope.block(new, meta) is None
    assert _scope.prior_open(meta, [new]) == []


# A block as the gate writes it at head c*40, each case below wrong in one field alone.
VALID_BLOCK = {"pr": 7, "head": "c" * 40, "base": "b" * 40, "round": 2, "open": []}


@pytest.mark.parametrize(
    "body",
    [
        "<!-- review-pr:{corrupt -->",
        _panel.carry_line(dict(VALID_BLOCK, head="f" * 40)),
        _panel.carry_line(dict(VALID_BLOCK, pr=8)),
        _panel.carry_line(dict(VALID_BLOCK, open="x")),
    ],
)
def test_a_newest_review_without_a_valid_block_resets_the_round(pr, body):
    """Never an older review's list: the round is full and carries nothing over."""
    root, work = pr
    post(
        work,
        posted("b" * 40, ["r1.1.1"]),
        review("c" * 40, body, at="2026-12-02T00:00:00Z"),
    )
    line, whole = scope(root, work)
    assert (work / "prior.jsonl").read_text() == ""
    assert whole is True
    assert line.startswith(
        "Scope: full -- PR #7 round 2, the whole diff (the last review by me"
    )
    assert "carries no valid review-pr block" in line


@pytest.mark.parametrize("body", ["", "Thanks, fixed in the next push.", None])
def test_a_reply_or_plain_review_after_a_card_is_no_round(pr, body):
    """Only a review holding the hidden block's marker is a card: a reply in a thread
    (a review of its own on GitHub) or a plain approval after it neither resets the
    round nor drops the open findings it carried."""
    root, work = pr
    reply = review("b" * 40, body, at="2026-12-02T00:00:00Z")
    post(work, posted("b" * 40, ["r1.1.1"]), reply)
    line, _ = scope(root, work)
    assert "round 2" in line and "carries no" not in line
    prior = [json.loads(x) for x in (work / "prior.jsonl").read_text().splitlines()]
    assert [p["id"] for p in prior] == ["r1.1.1"]


FORGED_EDIT = [
    {"last_edited_at": "2026-12-03T00:00:00Z", "editor": "me"},
    {"last_edited_at": None, "editor": "maint"},
    {"last_edited_at": "2026-12-03T00:00:00Z", "editor": None},
]


@pytest.mark.parametrize("strip", [False, True], ids=["forged", "stripped"])
@pytest.mark.parametrize("edit", FORGED_EDIT)
def test_a_review_edited_after_it_was_submitted_carries_no_block(pr, edit, strip):
    """A write-access user edits the reviewer's newest review, its author unchanged,
    its block now a round of 41 with a forged blocker, or stripped from the body. The
    edited review still resets the round: the round is the newest unedited block's + 1,
    full, and carries nothing -- neither the forged findings nor the older review's."""
    root, work = pr
    old, new = "b" * 40, "c" * 40
    forged = {
        "pr": 7,
        "head": new,
        "round": 41,
        "open": [open_finding("r1.1.1", problem="forged")],
    }
    edited = dict(
        review(
            new,
            "Review: LGTM" if strip else "Review: LGTM\n\n" + _panel.carry_line(forged),
            at="2026-12-02T00:00:00Z",
        ),
        **edit,
    )
    post(work, posted(old, ["r1.1.2"]), edited)
    line, whole = scope(root, work)
    assert (work / "prior.jsonl").read_text() == ""
    assert whole is True
    assert line.startswith(
        "Scope: full -- PR #7 round 2, the whole diff (the last review by me"
    )
    assert (
        "carries no valid review-pr block (it was edited after it was posted)" in line
    )


def test_a_pending_review_is_no_round(pr):
    """A PENDING review is not submitted, so nobody else sees it: even holding a
    block, it neither counts as a round nor resets one."""
    root, work = pr
    pending = dict(posted("c" * 40, ["r1.1.9"], at="2026-12-02T00:00:00Z", rnd=2))
    pending["state"] = "PENDING"
    post(work, posted("b" * 40, ["r1.1.1"]), pending)
    line, _ = scope(root, work)
    assert "round 2" in line and "carries no" not in line
    prior = [json.loads(x) for x in (work / "prior.jsonl").read_text().splitlines()]
    assert [p["id"] for p in prior] == ["r1.1.1"]


@pytest.mark.parametrize("missing", ["last_edited_at", "editor"])
def test_a_review_not_known_to_be_unedited_carries_no_block(pr, missing):
    """A row without GraphQL's edit fields (the REST API's shape) is not known to be
    the text the gate wrote: no round, nothing carried."""
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    row = posted("b" * 40, ["r1.1.1"])
    del row[missing]
    info = _scope.round_of(meta, [row], root)
    assert info["round"] == 1 and "reset" in info
    assert _scope.prior_open(meta, [row]) == []


def test_an_edited_older_review_leaves_the_newest_block_standing(pr):
    """Only a block's own review decides it: an edit to an older review does not reach
    the newest unedited one's round or findings."""
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    old = dict(posted("b" * 40, ["r1.1.9"]), **FORGED_EDIT[0])
    new = posted("c" * 40, ["r1.1.1"], at="2026-12-02T00:00:00Z")
    info = _scope.round_of(meta, [old, new], root)
    assert info["round"] == 2 and info["old_head"] == "c" * 40 and "reset" not in info
    assert _scope.prior_open(meta, [old, new]) == [open_finding("r1.1.1")]


def test_a_last_reviewed_head_that_is_gone_makes_a_full_round(pr):
    root, work = pr
    post(work, posted("e" * 40, ["r1.1.1"]))
    line, whole = scope(root, work)
    assert whole is True
    assert line.startswith(
        "Scope: full -- PR #7 round 2, the whole diff (last reviewed head eeee"
    )
    assert not (work / _scope.RANGE_DIFF).exists()


def test_git_failing_on_a_last_reviewed_head_it_has_stops_the_run(pr, monkeypatch):
    """A last reviewed head git holds is not gone: git failing to diff it is no answer,
    and the run stops rather than widening the round to the whole diff."""
    root, work = pr
    rebased(root, work)

    def fails(*_):
        raise _scope.ScopeError("range-diff failed")

    monkeypatch.setattr(_scope, "range_diff", fails)
    assert _scope.record(work, root) == 3
    assert not (work / _scope.RECORD).exists()


def test_the_round_is_the_carried_blocks_plus_one_even_at_a_head_seen_before(pr):
    """H1 was round 1, H2 round 2; the PR goes back to H1. The round is 3, read from
    H2's block, so no new id
    r3.* is an id H2 carried (r2.*), and the range-diff runs from H2, the head that block
    was posted on."""
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    h1, h2 = meta["headRefOid"], "c" * 40
    rows = [
        posted(h1, ["r1.1.1"]),
        posted(h2, ["r2.1.1"], at="2026-12-02T00:00:00Z", rnd=2),
    ]
    info = _scope.round_of(meta, rows, root)
    assert info["round"] == 3 and info["old_head"] == h2
    assert _scope.prior_open(meta, rows) == [open_finding("r2.1.1")]


@pytest.mark.parametrize(
    "ids, says",
    [(["r1.1.1"], "and drop the 1 open finding(s) it carries"), ([], "again; review")],
    ids=["open-findings", "lgtm"],
)
def test_a_second_run_at_the_head_of_the_newest_card_is_refused(pr, capsys, ids, says):
    """The newest card is at the PR's head with a valid block: a second card would count
    its round again, and drop the open findings it carries when it carries any, so
    record stops (4), writes no scope.json and says which. A card at the head that is not
    the newest (the PR came back to it) is a new round."""
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    head = meta["headRefOid"]
    post(work, posted(head, ids))
    assert _scope.record(work, root) == 4
    assert not (work / _scope.RECORD).exists()
    assert says in capsys.readouterr().err
    post(
        work,
        posted(head, ["r1.1.1"]),
        posted("c" * 40, ["r2.1.1"], at="2026-12-02T00:00:00Z", rnd=2),
    )
    assert _scope.card_at_head(meta, _scope.reviews(work)) is None


@pytest.mark.parametrize(
    "change",
    [FORGED_EDIT[0], {"body": "LGTM", **FORGED_EDIT[0]}],
    ids=["edited-card", "edited-approval"],
)
def test_an_edited_review_at_the_head_resets_the_round_like_any(pr, change):
    """An edited review is no valid block wherever it is: newest at the PR's head, after
    an older card at another head, it resets the round -- a full round carrying none
    of the older card's findings -- and refuses nothing."""
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    older = posted("b" * 40, ["r1.1.9"])
    newest = dict(
        posted(meta["headRefOid"], ["r2.1.1"], at="2026-12-02T00:00:00Z", rnd=2),
        **change,
    )
    rows = [older, newest]
    assert _scope.card_at_head(meta, rows) is None
    info = _scope.round_of(meta, rows, root)
    assert "reset" in info and _scope.prior_open(meta, rows) == []
    post(work, *rows)
    assert _scope.record(work, root) == 0


@pytest.mark.parametrize("rnd", [0, -1, True, "2", None])
def test_a_block_whose_round_is_not_a_round_is_no_block(pr, rnd):
    root, work = pr
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    rows = [posted("b" * 40, ["r1.1.1"], rnd=rnd)]
    info = _scope.round_of(meta, rows, root)
    assert info["round"] == 1 and "reset" in info
    assert _scope.prior_open(meta, rows) == []


def test_the_review_depth_attribute_is_the_merge_bases(tmp_path):
    """scope.json carries each file's review-depth from the .gitattributes of the merge
    base: the repository's declaration, which the PR's own .gitattributes does not
    change (it marks x.cpp data at its head; x.cpp stays unspecified). A rename carries
    the attribute of each of its paths, its source's read at the merge base too
    (k.cpp moved to r.csv is unspecified at k.cpp)."""
    root, work = tmp_path / "repo", tmp_path / "work"
    root.mkdir()
    work.mkdir()
    run(root, "init", "-q")
    attrs = "*.csv review-depth=data\n"
    body = "".join(f"int v{i};\n" for i in range(20))
    base = commit(
        root, {".gitattributes": attrs, "t.csv": "a\n", "x.cpp": "a\n", "k.cpp": body}
    )
    run(root, "rm", "-q", "k.cpp")
    head = commit(
        root,
        {
            ".gitattributes": attrs + "*.cpp review-depth=data\n",
            "t.csv": "b\n",
            "x.cpp": "b\n",
            "r.csv": body + "int w;\n",
        },
    )
    meta = {
        "number": 7,
        "baseRefOid": base,
        "headRefOid": head,
    }
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (work / "pr.diff").write_bytes(run(root, "diff", "-M", base, head))
    (work / _scope.REVIEWS).write_text("", encoding="utf-8")
    assert scope(root, work)[1] is True
    files = json.loads((work / _scope.RECORD).read_text())["files"]
    got = {p: f[_scope.REVIEW_DEPTH] for p, f in files.items()}
    want = {
        ".gitattributes": {".gitattributes": "unspecified"},
        "r.csv": {"r.csv": "data", "k.cpp": "unspecified"},
        "t.csv": {"t.csv": "data"},
        "x.cpp": {"x.cpp": "unspecified"},
    }
    assert got == want


def test_a_renames_status_and_counts_are_read_at_one_attribute_source(tmp_path):
    """A rename whose two sides differ in line endings, with the PR's
    `*.cpp -diff` checked out. Status and counts both come from one git diff at the merge
    base's attributes: R, 10 and 10, never D and A beside a rename's counts."""
    root, work = tmp_path / "repo", tmp_path / "work"
    root.mkdir()
    work.mkdir()
    run(root, "init", "-q")
    lines = [f"int value_{i} = {i};" for i in range(1, 11)]
    attrs = "*.csv review-depth=data\n"
    crlf = "".join(f"{x}\r\n" for x in lines)
    base = commit(root, {".gitattributes": attrs, "k.cpp": crlf})
    run(root, "rm", "-q", "k.cpp")
    lf = "".join(f"{x}\n" for x in lines)
    head = commit(root, {".gitattributes": attrs + "*.cpp -diff\n", "k2.cpp": lf})
    meta = {"number": 7, "baseRefOid": base, "headRefOid": head}
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (work / "pr.diff").write_bytes(_scope.pr_diff(root, meta))
    _head, _mbase, files = _scope.facts(work, root)
    assert files["k2.cpp"] == ("R", 10, 10, False, "k.cpp") and "k.cpp" not in files


def test_a_base_that_moved_past_the_fork_is_read_at_the_merge_base(
    tmp_path, monkeypatch
):
    """Main moves past the PR's fork point -- a file the PR does not touch
    changes, and .gitattributes declares x.cpp data -- and baseRefOid is main's tip. The
    files, their counts, their review-depth and every --attr-source are the merge base's
    (the fork point), never the tip's: from the tip, main's own change would read as the
    PR's, and x.cpp as data."""
    root, work = tmp_path / "repo", tmp_path / "work"
    root.mkdir()
    work.mkdir()
    run(root, "init", "-q", "-b", "main")
    fork = commit(root, {".gitattributes": "", "x.cpp": "a\n", "m.py": "m = 1\n"})
    run(root, "checkout", "-q", "-b", "pr")
    head = commit(root, {"x.cpp": "a\nb\n"})
    run(root, "checkout", "-q", "main")
    tip = commit(root, {".gitattributes": "*.cpp review-depth=data\n", "m.py": "m=2\n"})
    meta = {"number": 7, "baseRefOid": tip, "headRefOid": head}
    (work / "pr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (work / "pr.diff").write_bytes(_scope.pr_diff(root, meta))
    (work / _scope.REVIEWS).write_text("", encoding="utf-8")
    calls, real = [], _scope.git
    monkeypatch.setattr(
        _scope, "git", lambda r, *a, **k: calls.append(a) or real(r, *a, **k)
    )
    assert scope(root, work)[1] is True
    kept = json.loads((work / _scope.RECORD).read_text(encoding="utf-8"))
    assert kept["merge_base"] == fork
    assert kept["files"] == {
        "x.cpp": {
            "status": "M",
            "additions": 1,
            "deletions": 0,
            "binary": False,
            _scope.REVIEW_DEPTH: {"x.cpp": "unspecified"},
            "from": None,
        }
    }
    sensitive = [a for a in calls if ATTRIBUTE_SENSITIVE & set(a)]
    assert sensitive and all(a[0] == f"--attr-source={fork}" for a in sensitive)


# git's commands whose answer .gitattributes can change (diff drivers, binary, renames,
# merge drivers, the attributes themselves).
ATTRIBUTE_SENSITIVE = {"diff-tree", "range-diff", "check-attr", "merge-tree"}


def test_every_attribute_sensitive_git_call_of_a_round_reads_the_merge_base(
    pr, monkeypatch
):
    """Every git call record makes on a later round (the range-diff, the diff,
    review-depth), seen at _scope.git, the one way to git:
    each that .gitattributes can change names the merge base as --attr-source (git_at).
    """
    root, work = pr
    rebased(root, work)
    calls, real = [], _scope.git
    monkeypatch.setattr(
        _scope, "git", lambda r, *a, **k: calls.append(a) or real(r, *a, **k)
    )
    assert scope(root, work)[1] is True
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    mbase = run(root, "merge-base", meta["baseRefOid"], meta["headRefOid"])
    source = f"--attr-source={mbase.decode().strip()}"
    sensitive = [a for a in calls if ATTRIBUTE_SENSITIVE & set(a)]
    pins = len(_scope.PINNED_CONFIG)
    assert {a[1 + pins] for a in sensitive} == ATTRIBUTE_SENSITIVE - {"merge-tree"}
    assert all(a[0] == source for a in sensitive), sensitive
    assert all(a[1 : 1 + pins] == _scope.PINNED_CONFIG for a in sensitive), sensitive


@pytest.mark.parametrize(
    "text",
    [None, '{"user": "me"}\n{not json\n', '{"user": "me"}\n[1]\n'],
    ids=["missing", "malformed", "not-a-review"],
)
def test_a_review_list_that_cannot_be_read_stops_the_run(pr, text):
    """A missing reviews.jsonl, or one with a line that is no review, is no list of
    reviews: ScopeError, never [] (which reads as a PR nobody reviewed: round 1, never
    already reviewed). record writes no scope.json and exits 3."""
    root, work = pr
    if text is None:
        (work / _scope.REVIEWS).unlink()
    else:
        (work / _scope.REVIEWS).write_text(text, encoding="utf-8")
    with pytest.raises(_scope.ScopeError):
        _scope.reviews(work)
    assert _scope.record(work, root) == 3
    assert not (work / _scope.RECORD).exists()


GRAPHQL = pathlib.Path(__file__).resolve().parent / "testdata" / "reviews_graphql.json"


def test_rows_from_graphql_maps_every_page():
    """gh's own output, recorded read-only: `gh api graphql --paginate --slurp` of
    ROCm/ATOM#4241's reviews at `first: 1`, three pages (hasNextPage true, true, false)
    in one compact JSON array, exactly as gh printed it."""
    rows = _scope.rows_from_graphql(GRAPHQL.read_bytes())
    assert [r["user"] for r in rows] == [
        "copilot-pull-request-reviewer",
        "valar-cop",
        "valarLip",
    ]
    assert rows[1] == {
        "node_id": "PRR_kwDOQQ5Hkc8AAAABcaNh2Q",
        "user": "valar-cop",
        "commit_id": "d541092dd76433555bc5862d7c4f7b5f50c5fb95",
        "submitted_at": "2026-12-05T07:53:22Z",
        "state": "COMMENTED",
        "body": "LGTM\n\nci green.",
        "last_edited_at": None,
        "editor": None,
        # Pages fetched before the query asked for a review's link hold none.
        "url": None,
    }
    assert rows[2]["state"] == "APPROVED" and all(map(_scope.unedited, rows))


def page(nodes, more):
    """One page of the reviews connection, as GraphQL sends it."""
    reviews = {"pageInfo": {"hasNextPage": more, "endCursor": "c"}, "nodes": nodes}
    return {"data": {"repository": {"pullRequest": {"reviews": reviews}}}}


def node(n, author, edited_at=None, editor=None):
    return {
        "id": f"PRR_{n}",
        "author": author and {"login": author},
        "commit": {"oid": str(n) * 40},
        "submittedAt": f"2026-12-0{n}T00:00:00Z",
        "state": "COMMENTED",
        "body": "b",
        "lastEditedAt": edited_at,
        "editor": editor and {"login": editor},
    }


def test_rows_from_graphql_keeps_edits_and_deleted_authors():
    """A review edited by maint, one edited with no editor GitHub names (editor null,
    lastEditedAt set), and one by a deleted account (author null)."""
    raw = json.dumps(
        [
            page([node(1, "me", "2026-12-02T00:00:00Z", "maint")], True),
            page([node(2, "me", "2026-12-03T00:00:00Z"), node(3, None)], False),
        ]
    )
    rows = _scope.rows_from_graphql(raw)
    assert (rows[0]["editor"], rows[1]["editor"]) == ("maint", None)
    assert not _scope.unedited(rows[0]) and not _scope.unedited(rows[1])
    assert rows[2]["user"] is None and _scope.unedited(rows[2])


def test_a_reviews_link_and_text_come_from_its_one_record():
    """GraphQL's pages are the reviews' one record: a review's link is kept in its row,
    and comments.txt heads each review by the id that row holds -- the id `raised_by`
    names and the card links -- beside the top-level comments, whole."""
    url = "https://github.com/x/y/pull/7#pullrequestreview-9"
    rows = _scope.rows_from_graphql(
        json.dumps([page([dict(node(1, "me"), url=url)], False)])
    )
    assert rows[0]["url"] == url
    comment = {"id": "IC_1", "author": {"login": "you"}, "body": "a\nb"}
    assert _scope.top_level_lines(rows, [comment, {"id": "IC_2", "body": " "}]) == [
        "[REVIEW me id=PRR_1]",
        "  b",
        "[COMMENT you id=IC_1]",
        "  a",
        "  b",
    ]


def test_rows_from_graphql_refuses_a_cut_or_foreign_output():
    """Pages that stop with a next page (or a last page whose hasNextPage is null or
    missing: only false ends them), pages not in gh's --slurp array (one page alone,
    or pages one after another), a page that is not the reviews connection, or a text
    that is no JSON: ScopeError, never a shorter list."""
    pages = json.loads(GRAPHQL.read_text())
    cut = json.dumps(pages[:2], separators=(",", ":"))
    unslurped = "".join(json.dumps(p, separators=(",", ":")) for p in pages)
    last = json.dumps(pages[-1])
    unsaid = page([node(1, "me")], None)
    unsaid_info = unsaid["data"]["repository"]["pullRequest"]["reviews"]["pageInfo"]
    null_last = json.dumps([unsaid])
    del unsaid_info["hasNextPage"]
    for bad in (
        cut,
        null_last,
        json.dumps([unsaid]),
        unslurped,
        last,
        '[{"data": {"repository": null}}]',
        "[]",
        "{x",
        "",
    ):
        with pytest.raises(_scope.ScopeError):
            _scope.rows_from_graphql(bad)


def test_fetch_saves_reviews_jsonl_from_the_raw_pages(tmp_path):
    """`_scope.py reviews <work>` (fetch.sh): reviews.jsonl from the saved pages; no
    pages, exit 3."""
    (tmp_path / _scope.REVIEWS_RAW).write_bytes(GRAPHQL.read_bytes())
    assert _scope.main(["reviews", str(tmp_path)]) == 0
    assert _scope.reviews(tmp_path) == _scope.rows_from_graphql(GRAPHQL.read_bytes())
    (tmp_path / _scope.REVIEWS_RAW).unlink()
    assert _scope.main(["reviews", str(tmp_path)]) == 3


def test_inline_comments_are_every_one_whole_by_author_and_id(tmp_path):
    """Every inline comment with a body is in comments.txt, whole: a bot's too (a
    review bot's comment is what a finding restating it names), headed by its author
    and its GitHub id, the id `raised_by` cites."""
    long = "x" * 400
    rows = [
        {
            "id": 1,
            "user": {"login": "me", "type": "User"},
            "body": "mine",
            "path": "a.py",
        },
        {
            "id": 2,
            "user": {"login": "copilot", "type": "Bot"},
            "body": f"a\n{long}",
            "path": "a.py",
        },
        {
            "id": 3,
            "user": {"login": "maint", "type": "User"},
            "body": "fix",
            "path": "b.py",
        },
        {
            "id": 4,
            "user": {"login": "maint", "type": "User"},
            "body": " ",
            "path": "b.py",
        },
    ]
    rows[2]["line"] = 7
    (tmp_path / "review_comments.json").write_text(json.dumps(rows), encoding="utf-8")
    assert _scope.inline_lines(rows) == [
        "[INLINE me id=1] a.py:",
        "  mine",
        "[INLINE copilot id=2] a.py:",
        "  a",
        f"  {long}",
        "[INLINE maint id=3] b.py:7",
        "  fix",
    ]
    assert _scope.main(["inline", str(tmp_path)]) == 0
    (tmp_path / "review_comments.json").write_text("{x", encoding="utf-8")
    assert _scope.main(["inline", str(tmp_path)]) == 3


def test_a_deleted_accounts_comment_is_headed_by_githubs_name_for_it():
    """GitHub returns a deleted account's review or comment with no author: comments.txt
    heads it by the name GitHub shows for it, the one the card links it by."""
    inline = [{"id": 5, "user": None, "body": "gone", "path": "a.py"}]
    assert _scope.inline_lines(inline)[0] == "[INLINE ghost id=5] a.py:"
    top = [{"id": "IC_9", "author": None, "body": "gone"}]
    assert _scope.top_level_lines([], top)[0] == "[COMMENT ghost id=IC_9]"
