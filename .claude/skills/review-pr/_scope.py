# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The card's Scope line and the round: which diff the reviewer read, and what did
earlier rounds leave open?

The PR's files come from one `git diff-tree -r --raw --numstat -z` from the merge base of
pr_meta.json's baseRefOid and headRefOid to that head (status and counts from one rename
detection), reading .gitattributes from the merge base (attr_source, git_at), never the
checkout. pr.diff is git's diff of the same two commits (pr_diff).

The round comes from the reviews fetch.sh saved from GraphQL (its raw pages, mapped to
reviews.jsonl by rows_from_graphql; a missing or malformed list stops the run), and only
from the reviews of the reviewer's own login (`gh_login`: the account gh is logged in
as, the one SKILL.md Step 8 posts the card under; compared as GitHub compares logins).
When gh cannot name it, no round is counted (ScopeError). No other account's review
counts: a block anyone else writes is text, and the round and the findings it
carries are the reviewer's alone, and only a review whose body holds the block's
marker (_panel.CARRY) is a card: a reply in a thread or a plain approval is none and
neither counts nor resets, nor does a pending review. A card counts with its hidden
block (_panel.carried) for this PR at the head it was posted on (GitHub's
`commit_id`), in a body nobody edited after it was submitted (`unedited`). When the
newest card is at the PR's head with such a block, the run stops (card_at_head): a
second card there would count that round again. An edited body is no longer the text the gate wrote, so its
block is no block. Such a review, when it is the newest, resets
the round like any review without a valid block, and its round does not count: the
number is the edited text's, and a reset carries nothing, so no id a new finding takes
can meet one it carries. The round is one more than the `round` of the newest valid
block -- the reviewer's own
state, so a head the PR returns to gets a new round, and a new finding's id
(`r<round>.<finder>.<line>`) is never one a carried finding holds. From round 2
the reviewer reads `git range-diff <old merge base>..<old head> <merge base>..<head>`
(range_diff.txt), from that block's head, which holds across a rebase: what changed
since, beside the whole diff every round reviews (_panel.py scopes a finding by the
PR's files alike in every round). The open
findings of the last round are that block's; they go to prior.jsonl. When the newest
review by that login carries no valid block, the round reviews the whole diff and
carries nothing over, never an older review's list; when the last reviewed head is no
longer fetchable, it reviews the whole diff. The Scope line says which.

The PR's files are git's: `--raw --numstat -z` names every path as
git stores it, a space or a non-ASCII byte included. scope.json carries that list
(`files`: path -> status, additions, deletions, whether git reads it as binary, the
`review-depth` attribute at the merge base of each of its paths -- the file's and a
rename's source -- and `from`, the merge base's path a rename was made from), and it
is the run's one list of the
PR's files: triage.py gives each of them its tier and reads its lines and blobs from
git (entry, blob), fetch.sh's head_images writes their head blobs (head-images), and _panel.py
takes a finding's file scope from it; triage.py never opens pr.diff (triage_test.py).

`record` runs in fetch.sh, before any review step: it writes scope.json with the Scope
line and whether it is whole (`full`), which _panel.py's gate copies into the
verdict and refuses to post without. It proves the reviewer was handed the whole diff
at that head; it does not prove every hunk was read.
"""

import functools
import json
import os
import pathlib
import re
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import _panel

RECORD = "scope.json"
REVIEWS = _panel.REVIEWS
REVIEWS_RAW = "reviews_graphql.json"
RANGE_DIFF = "range_diff.txt"
# The git attribute a repository's .gitattributes sets to `data` on its files whose
# content is data or configuration (a table, a JSON config, an image, a licence): depth
# reads such a file as no code (_aiter_triage.deep_reasons).
REVIEW_DEPTH = "review-depth"


class ScopeError(Exception):
    """A fact could not be fetched; the message names which."""


def git(root, *args, stdin=None):
    """stdout of git in `root` (_panel.git: no system or global config, no GIT_*)."""
    try:
        return _panel.git(root, *args, stdin=stdin)
    except _panel.GitError as exc:
        raise ScopeError(str(exc)) from exc


def attr_source(root, meta):
    """The run's one attribute source: the merge base of pr_meta.json's baseRefOid and
    headRefOid. Every git call whose answer .gitattributes can change -- a diff (binary,
    renames), a merge (merge drivers), an apply, check-attr -- reads them from this
    commit's tree through git_at (Python) or git_attr (_fetch_lib.sh, which asks this
    function), never from the checkout's, which holds whichever commit is checked out:
    a PR's own `*.cpp -diff` or `merge=union` there would change the answer. None is
    given where the clone's own state would change it too (clone_refusal)."""
    head, base = meta.get("headRefOid") or "", meta.get("baseRefOid") or ""
    if not head or not base:
        raise ScopeError("pr_meta.json carries no headRefOid or baseRefOid")
    why = clone_refusal(root)
    if why:
        raise ScopeError(why)
    return git(root, "merge-base", base, head).decode().strip()


# The clone's config keys that change the bytes of git_at's output (a diff's paths, its
# blob ids, its context lines), each pinned to git's default on every call, so the
# clone's own config -- which _panel.git keeps -- cannot change them: core.quotePath
# (a non-ASCII path quoted as octal escapes), core.abbrev (the length git computes for
# the repository's size), diff.suppressBlankEmpty (a blank context line keeps its space),
# diff.renameLimit (past it, git lists renamed files as deleted and added),
# core.bigFileThreshold (a text file past it is diffed as binary), core.attributesFile
# (attributes of the clone's own, read beside `source`'s: none), diff.indentHeuristic
# (where a hunk of repeated lines starts, so where a carried line is followed to).
PINNED_CONFIG = (
    "-c",
    "core.quotePath=true",
    "-c",
    "core.abbrev=auto",
    "-c",
    "diff.suppressBlankEmpty=false",
    "-c",
    "diff.renameLimit=1000",
    "-c",
    "core.bigFileThreshold=512m",
    "-c",
    f"core.attributesFile={os.devnull}",
    "-c",
    "diff.indentHeuristic=true",
)
# What of the clone changes git_at's output and no `-c` can unset: a diff driver's
# keys that make a file binary or name a hunk's function (diff.<driver>.*, `default`
# the driver of every file), and attributes of the clone's own (info/attributes).
UNPINNABLE_CONFIG = r"^diff\..+\.(binary|xfuncname|funcname)$"


def clone_refusal(root):
    """Why the clone's own state would change git_at's output (UNPINNABLE_CONFIG set,
    or an info/attributes with a line), or None."""
    try:
        keys = _panel.git(
            root, "config", "--name-only", "--get-regexp", UNPINNABLE_CONFIG
        )
    except _panel.GitError as exc:
        # Exit 1 is git's "no such key"; any other is no answer.
        if exc.status != 1:
            raise ScopeError(str(exc)) from exc
        keys = b""
    if keys.strip():
        names = ", ".join(keys.decode("utf-8", "replace").split())
        return f"the clone's config sets {names}, which changes git's diff"
    path = git(root, "rev-parse", "--git-path", "info/attributes").decode().strip()
    attrs = pathlib.Path(root, path)
    lines = attrs.read_text("utf-8", "replace").splitlines() if attrs.is_file() else []
    if any(s.strip() and not s.lstrip().startswith("#") for s in lines):
        return f"the clone's {path} sets attributes, which change git's diff"
    return None


def git_at(root, source, *args, stdin=None):
    """stdout of git in `root` with the .gitattributes of commit `source` (attr_source),
    under PINNED_CONFIG; ScopeError where the clone's own state would change it
    (clone_refusal)."""
    why = clone_refusal(root)
    if why:
        raise ScopeError(why)
    return git(root, f"--attr-source={source}", *PINNED_CONFIG, *args, stdin=stdin)


# The diff the reviewer reads (pr.diff) and the one facts() counts: both git's plumbing,
# `git diff-tree -r` (diff_tree), with the same options. _panel.git drops the system and
# global config but not the clone's own. Of the clone's diff.* and color.* keys the
# plumbing reads none of these: diff.context, diff.interHunkContext, color.diff,
# color.ui, diff.noprefix, diff.mnemonicPrefix, diff.relative, diff.renames,
# diff.algorithm, diff.external, diff.submodule; the core.* keys it reads that change
# its bytes are PINNED_CONFIG's. _scope_test.py's ADVERSARIAL_CONFIG sets each of these
# keys, PINNED_CONFIG's included, to a value not its default, in the clone and in the
# global file, and pr.diff and the lists stay the same bytes. What the plumbing does
# read, each option below overrides: a driver's command or textconv (diff.<driver>.*,
# through .gitattributes) and diff.ignoreSubmodules; and the rest fix what is asked of it
# whatever its defaults: renames detected, myers, a/ and b/ prefixes, the whole tree, a
# submodule as its commit ids.
DIFF_OPTS = (
    "--no-ext-diff",
    "--no-textconv",
    "--diff-algorithm=myers",
    "-M",
    "--src-prefix=a/",
    "--dst-prefix=b/",
    "--no-relative",
    "--ignore-submodules=none",
    "--submodule=short",
)


# After a diff's two objects: without it git also reads each as a path of the checkout,
# and one a file of that name is "ambiguous" -- a PR could name a file after an id.
ENDS_REVISIONS = "--"


def diff_tree(root, source, old, new, *opts):
    """stdout of `git diff-tree -r <opts> <old> <new>`, at the attributes of `source`
    (git_at). The two are revisions whatever the checkout holds (ENDS_REVISIONS)."""
    return git_at(root, source, "diff-tree", "-r", *opts, old, new, ENDS_REVISIONS)


def pr_diff(root, meta):
    """git's diff from the merge base to pr_meta.json's head, with every binary change
    in it (`--binary`): pr.diff (fetch.sh merge_base_diff)."""
    source = attr_source(root, meta)
    return diff_tree(
        root, source, source, meta["headRefOid"], "-p", *DIFF_OPTS, "--binary"
    )


def fields(raw):
    """The NUL-separated fields of a `-z` output."""
    out = raw.decode("utf-8", "surrogateescape").split("\0")
    return out[:-1] if out and out[-1] == "" else out


def numstat_fields(f):
    """{path: (additions, deletions, binary)} from the fields of `--numstat -z`; a
    rename's entry has an empty path followed by its source and destination fields. A
    file git counts no lines of (`-`) is binary, its counts 0, as GitHub reports them.
    A path with several records is one change: `git apply` reads a type change (a file
    made a link or a submodule, a link made a file) as the deletion and the addition of
    one path, so its records are summed, binary if any of them is.
    """
    out, i = {}, 0
    while i < len(f):
        add, dele, path = f[i].split("\t", 2)
        if not path:
            path, i = f[i + 2], i + 2
        binary = add == "-"
        was_add, was_del, was_binary = out.get(path, (0, 0, False))
        out[path] = (
            was_add + (0 if binary else int(add)),
            was_del + (0 if binary else int(dele)),
            was_binary or binary,
        )
        i += 1
    return out


def changes(raw):
    """{path: (status letter, additions, deletions, binary, source)} from ONE `git diff-tree
    --raw --numstat -z`: its raw records first (`:<modes> <oids> <status>`, then the
    path, or a rename's or copy's source and destination), then its numstat records, so
    a path's status and counts come from one rename detection. `source` is the path a
    rename or copy was made from (the record's first path), None for any other change.
    A path in one part and not the other, or in two raw records, is ScopeError."""
    f, i, status = fields(raw), 0, {}
    while i < len(f) and f[i].startswith(":"):
        letter = f[i].split(" ")[4][0]
        path, source, step = (
            (f[i + 2], f[i + 1], 3) if letter in "RC" else (f[i + 1], None, 2)
        )
        if path in status:
            raise ScopeError(f"git diff-tree --raw named {path!r} twice")
        status[path], i = (letter, source), i + step
    counts = numstat_fields(f[i:])
    if set(counts) != set(status):
        raise ScopeError(
            "git diff-tree --raw --numstat named different paths in its parts"
        )
    return {p: (status[p][0], *counts[p], status[p][1]) for p in counts}


def depth_attrs(root, rev, paths):
    """{path: its REVIEW_DEPTH attribute} as `git check-attr -z` reads it from the
    .gitattributes files of the tree of `rev` (git_at; `unspecified` where none sets
    it): the repository declares which of its files are data, not this skill."""
    if not paths:
        return {}
    raw = git_at(root, rev, "check-attr", "-z", REVIEW_DEPTH, "--", *paths)
    f = fields(raw)
    if len(f) % 3:
        raise ScopeError(f"git check-attr printed {len(f)} fields, not path triples")
    return {f[i]: f[i + 2] for i in range(0, len(f), 3)}


def _paths_of(found):
    """Every path changes()' {path: (..., source)} names: each path, and each source."""
    return {q for p, change in found.items() for q in (p, change[-1]) if q is not None}


def entry(root, rev, path):
    """(mode, type, oid) of `path` in the tree of `rev` (_panel.tree_entry), or None
    when the tree holds nothing there; ScopeError where git cannot answer."""
    try:
        return _panel.tree_entry(root, rev, path)
    except _panel.GitError as exc:
        raise ScopeError(str(exc)) from exc


def reached(root, rev, path):
    """The path the tree of `rev` holds that `path` reaches through its links
    (_panel.resolved_path), or None; ScopeError where git cannot answer."""
    try:
        return _panel.resolved_path(root, rev, path)
    except _panel.GitError as exc:
        raise ScopeError(str(exc)) from exc


def blob(root, rev, path):
    """The bytes of the regular file `path` at `rev`, or None when there is none there (a
    directory, a symbolic link and a submodule are none)."""
    oid = file_at(root, rev, path)
    return None if oid is None else git(root, "cat-file", "blob", oid)


def file_at(root, rev, path):
    """The blob of the regular file `path` at `rev` (_panel.file_oid), or None;
    ScopeError where git cannot answer."""
    try:
        return _panel.file_oid(root, rev, path)
    except _panel.GitError as exc:
        raise ScopeError(str(exc)) from exc


def base_path(path, change):
    """Where the merge base holds what scope.json's `change` to `path` changed: the path
    a rename or copy was made from (`from`), else `path` itself."""
    return path if change["from"] is None else change["from"]


def read_meta(work):
    """pr_meta.json."""
    try:
        return json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ScopeError(f"pr_meta.json unreadable: {exc}") from exc


def facts(work, root):
    """(head, merge base, {path: (status, additions, deletions, binary, source)})."""
    meta = read_meta(pathlib.Path(work))
    mbase, head = attr_source(root, meta), meta["headRefOid"]
    raw = diff_tree(root, mbase, mbase, head, "--raw", "--numstat", "-z", *DIFF_OPTS)
    return head, mbase, changes(raw)


def login_of(user):
    """The login of a review's `user`: reviews.jsonl keeps it as a string, the REST
    API's own rows as an object."""
    return user.get("login") if isinstance(user, dict) else user


@functools.lru_cache(maxsize=1)
def gh_login():
    """The login gh is authenticated as: the account Step 8 posts the card under, whose
    reviews are this skill's rounds; ScopeError when gh cannot name it."""
    try:
        out = subprocess.run(
            ["gh", "api", "user", "--jq", ".login"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ScopeError(f"gh cannot name the reviewer's login: {exc}") from exc
    if not out:
        raise ScopeError("gh named no login for the reviewer")
    return out


def reviews(work):
    """The PR's reviews (reviews.jsonl, rows_from_graphql's), oldest first. A file that
    is missing or holds a line that is no JSON object is no list of reviews: ScopeError,
    never an empty list, which would read as a PR nobody reviewed."""
    path = pathlib.Path(work) / REVIEWS
    try:
        text = path.read_text(encoding="utf-8")
        rows = [json.loads(r) for r in text.splitlines() if r.strip()]
    except (OSError, ValueError) as exc:
        raise ScopeError(f"{REVIEWS} unreadable: {exc}") from exc
    if not all(isinstance(r, dict) for r in rows):
        raise ScopeError(f"{REVIEWS} holds a line that is no review")
    return sorted(rows, key=lambda r: r.get("submitted_at") or "")


def _login(actor):
    """GraphQL's actor object's login; None for none (a deleted account: GitHub's ghost)."""
    return actor.get("login") if isinstance(actor, dict) else None


def rows_from_graphql(raw):
    """reviews.jsonl's rows from `gh api graphql --paginate --slurp`'s output (bytes or
    text: one JSON array of every page's response). Every page must hold the PR's
    reviews connection, and the last must say there is no next page; else ScopeError.
    A review's author and editor are their logins (None for none), its commit its oid;
    lastEditedAt and editor are kept as GraphQL says them (`unedited`); its `url`, the
    link a card gives the review a finding restates, where GraphQL gives one.
    """
    try:
        slurped = json.loads(raw)
        if not isinstance(slurped, list):
            raise ScopeError(f"{REVIEWS_RAW}: not gh's --slurp array of pages")
        pages = [p["data"]["repository"]["pullRequest"]["reviews"] for p in slurped]
        if not pages or pages[-1]["pageInfo"]["hasNextPage"] is not False:
            raise ScopeError(f"{REVIEWS_RAW}: the pages end before the last one")
        return [
            {
                "node_id": node["id"],
                "user": _login(node["author"]),
                "commit_id": (node["commit"] or {}).get("oid"),
                "submitted_at": node["submittedAt"],
                "state": node["state"],
                "body": node["body"],
                "last_edited_at": node["lastEditedAt"],
                "editor": _login(node["editor"]),
                "url": node.get("url"),
            }
            for page in pages
            for node in page["nodes"]
        ]
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ScopeError(f"{REVIEWS_RAW}: not GraphQL's review pages: {exc!r}") from exc


def save_reviews(work):
    """fetch.sh: reviews.jsonl from the raw GraphQL pages it saved (rows_from_graphql)."""
    work = pathlib.Path(work)
    try:
        rows = rows_from_graphql((work / REVIEWS_RAW).read_bytes())
    except OSError as exc:
        raise ScopeError(f"{REVIEWS_RAW} unreadable: {exc}") from exc
    _panel.write_jsonl(work / REVIEWS, rows)
    return 0


def unedited(review):
    """Whether GitHub says the review's body is the text it was submitted with: no
    `last_edited_at` and no `editor` (GraphQL's lastEditedAt and editor, both read by
    fetch.sh). The author stays the reviewer when a write-access user edits a review,
    so only this says the body is still the one the gate wrote. A row without either
    field is not known to be unedited."""
    return (
        "last_edited_at" in review
        and review["last_edited_at"] is None
        and "editor" in review
        and review["editor"] is None
    )


def block(review, meta):
    """The hidden block of one review, when it is a valid one (block_problem); else
    None."""
    return None if block_problem(review, meta) else _panel.carried(review.get("body"))


def block_problem(review, meta):
    """Why one review holds no valid block of this skill's, or '': a block for this PR
    at the head the review was posted on, with a round (1 on), the base tip its
    base-side lines are at, and a list of open findings, each one a gate could have
    carried (_panel.carried_problem), in a body nobody edited after it was submitted
    (`unedited`)."""
    if not unedited(review):
        return "it was edited after it was posted"
    data = _panel.carried(review.get("body"))
    if not data:
        if _panel.CARRY in (review.get("body") or ""):
            return "its block does not parse as one the gate writes"
        return "it holds no review-pr block"
    if data.get("pr") != meta.get("number"):
        return "its block is not this PR's"
    if data.get("head") != review.get("commit_id"):
        return "its block does not name the head it was posted on"
    if "round" not in data:
        return "its block names no round"
    if type(data["round"]) is not int or data["round"] < 1:
        return "its block's round is no round number"
    # The base tip its lines on the base side are at (prior_here).
    if "base" not in data:
        return (
            "its block names no base tip (a card of a review-pr before it carried one)"
        )
    if not isinstance(data["base"], str) or not SHA40.fullmatch(data["base"]):
        return "its block's base tip is no full commit id"
    rows = data.get("open")
    if not isinstance(rows, list):
        return "its block holds no list of open findings"
    for row in rows:
        why = _panel.carried_problem(row)
        if why:
            return f"an open finding of its block is none a gate carries: {why}"
    return ""


def mine(meta, rows):
    """[(review, block or None)], oldest first, of own_cards: every submitted review by
    the reviewer's login (`gh_login`) whose body holds the hidden block's marker
    (_panel.CARRY) or was edited after it was submitted, and no other, at any head. An
    unedited reply in a thread or plain approval is no card, so it neither counts as a
    round nor resets one; an edited body may be a card whose block was stripped, so it
    resets the round, at the PR's head as anywhere. A newest card at the head whose
    block is valid stops the run before its round is used (card_at_head)."""
    return [(review, block(review, meta)) for review in own_cards(rows)]


def own_cards(rows):
    """Every review of `rows` (oldest first) that is a card of this skill's by the
    reviewer's login, at any head: mine()'s test of a card. A PENDING review is not
    submitted: nobody else sees it, so it is no card."""
    if not rows:
        return []
    me = _panel.login_key(gh_login())
    out = []
    for review in rows:
        oid = review.get("commit_id")
        if not isinstance(oid, str) or not oid:
            continue
        if review.get("state") == "PENDING":
            continue
        body = review.get("body")
        if unedited(review) and not (isinstance(body, str) and _panel.CARRY in body):
            continue
        who = login_of(review.get("user"))
        if isinstance(who, str) and _panel.login_key(who) == me:
            out.append(review)
    return out


def card_at_head(meta, rows):
    """(the reviewer's newest card, its block) when that card is at the PR's head and
    its block is valid, else None. A second card at that head would count the round
    again, and replace the open findings that block carries for good. A newest card at
    the head with no valid block (edited) is a reset like any (mine): the run goes on.
    """
    cards = own_cards(rows)
    head = meta.get("headRefOid") or ""
    if not cards or cards[-1]["commit_id"] != head:
        return None
    found = block(cards[-1], meta)
    return None if found is None else (cards[-1], found)


def round_of(meta, rows, root):
    """{"round", "old_head", "old_base", "new_base"} (the bases only for a range-diff): the
    round after the newest valid block's, from that block's head; with "reset" when the
    newest of this skill's reviews carries no valid block: that round is full and
    carries nothing over, whatever older reviews carried."""
    head, base = meta.get("headRefOid") or "", meta.get("baseRefOid") or ""
    posted = mine(meta, rows)
    blocks = [(review, data) for review, data in posted if data]
    last = blocks[-1] if blocks else None
    info = {
        "round": last[1]["round"] + 1 if last else 1,
        "old_head": last[0]["commit_id"] if last else "",
    }
    if posted and posted[-1][1] is None:
        newest = posted[-1][0]
        info["reset"] = (
            f"the last review by {gh_login()}, at {newest['commit_id'][:12]}, carries "
            f"no valid review-pr block ({block_problem(newest, meta)}), so no open "
            "finding is carried over"
        )
        return info
    if not last:
        return info
    # Gone is GitHub's answer, not git's failure: fetch.sh fetched every commit GitHub
    # still has (has_commit), so a last reviewed head that is no commit here is gone; any
    # other git error stops the run.
    if not is_commit(root, info["old_head"]):
        info["gone"] = True
        return info
    info["old_base"] = git(root, "merge-base", base, info["old_head"]).decode().strip()
    info["new_base"] = git(root, "merge-base", base, head).decode().strip()
    return info


def is_commit(root, oid):
    """Whether `root` holds commit `oid`, as git answers it (`rev-parse --verify
    --quiet`): False where it exits 1 -- an object it cannot find, and one it finds but
    cannot read (an empty loose file, a missing pack), alike to git -- and ScopeError
    where it dies. fetch.sh's has_commit asks this same question (`held`) before it
    fetches by sha and again after, so a commit GitHub still has is never gone here."""
    try:
        _panel.git(
            root,
            "rev-parse",
            "--verify",
            "--quiet",
            "--end-of-options",
            f"{oid}^{{commit}}",
        )
    except _panel.GitError as exc:
        if exc.status == 1:
            return False
        raise ScopeError(str(exc)) from exc
    return True


def newest_block(meta, rows):
    """The block of the newest of this skill's reviews, checked by `block`; None when
    that review carries no valid one (never an older review's)."""
    posted = mine(meta, rows)
    return posted[-1][1] if posted else None


def prior_open(meta, rows):
    """The open findings the newest of this skill's reviews carried, as it carried
    them; [] when it carries no valid block."""
    return list((newest_block(meta, rows) or {}).get("open", []))


def prior_here(root, meta, rows, base):
    """prior_open's findings, each where it is in this run's trees (followed): a
    block's lines are at the head it was posted on and the base tip it names, so each
    is followed from those to this head and to this run's base tip (`base`)."""
    data = newest_block(meta, rows)
    if not data:
        return []
    source = attr_source(root, meta)
    ends = {"head": (data["head"], meta["headRefOid"]), "base": (data["base"], base)}
    return [followed(root, source, *ends[row["side"]], row) for row in data["open"]]


SHA40 = re.compile(r"[0-9a-f]{40}")
# A hunk header of `git diff -U0`: its old and new start line and line count.
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)


def followed(root, source, old, new, row):
    """`row` (a carried finding) with its file and line where they are at `new`, from
    where they were at `old`, by git's diff of the two: a rename followed (renamed), a
    line moved by the hunks above it. One whose line a hunk changed is at that hunk's
    start at `new`, and `changed`; so is one whose file is gone at `new`, or whose
    `old` git does not hold (a gone head), each where it was: the readers re-check it
    there."""
    if old == new or row["file"] in _panel.PR_TEXT:
        return row
    if not is_commit(root, old):
        return dict(row, changed=True)
    dest = renamed(root, source, old, new, row["file"])
    if dest is None:
        return dict(row, changed=True)
    line = row["line"]
    if line is None:
        return dict(row, file=dest)
    # Each side's file; none there (a directory, a submodule or a link) is a change.
    blobs = file_at(root, old, row["file"]), file_at(root, new, dest)
    if None in blobs:
        return dict(row, changed=True)
    # The diff of the two blobs alone, never of a tree a pathspec cuts (a file moved
    # into a directory of its own name is in no cut that leaves the rest out), each read
    # as text (`--text`: a file git or its attributes call binary has lines too).
    patch = git_at(
        root,
        source,
        "diff",
        "-U0",
        "--inter-hunk-context=0",
        "--text",
        "--no-color",
        *DIFF_OPTS,
        *blobs,
        ENDS_REVISIONS,
    ).decode("utf-8", "surrogateescape")
    shift = 0
    for hunk in HUNK.finditer(patch):
        a, b, c, d = (1 if n is None else int(n) for n in hunk.groups())
        if b == 0:
            # Lines added after old line `a`: the lines below it move down.
            if line <= a:
                break
            shift += d
            continue
        if line < a:
            break
        if line < a + b:
            return dict(row, file=dest, line=max(c, 1), changed=True)
        shift += d - b
    return dict(row, file=dest, line=line + shift)


def renamed(root, source, old, new, path):
    """`path` of `old` as `new` names it: itself, where git's rename detection moved
    it (DIFF_OPTS, as pr.diff and the file list detect it), or None where it is
    deleted."""
    out = fields(diff_tree(root, source, old, new, "--name-status", "-z", *DIFF_OPTS))
    i = 0
    while i < len(out):
        status = out[i]
        if status[:1] in ("R", "C"):
            if status[:1] == "R" and out[i + 1] == path:
                return out[i + 2]
            i += 3
            continue
        if status == "D" and out[i + 1] == path:
            return None
        i += 2
    return path


def range_diff(root, source, info, head):
    """git range-diff of the last reviewed head against this one."""
    old = f"{info['old_base']}..{info['old_head']}"
    new = f"{info['new_base']}..{head}"
    return git_at(root, source, "range-diff", "--no-color", old, new)


def round_words(info, head):
    """The round's words for the Scope line: every round reviews the whole diff, and a
    later one names what changed since the last reviewed head (range_diff.txt)."""
    n, old = info["round"], info.get("old_head", "")
    if info.get("reset"):
        return f"round {n}, the whole diff ({info['reset']})"
    if n == 1:
        return "round 1, the whole diff"
    if info.get("gone"):
        return f"round {n}, the whole diff (last reviewed head {old[:12]} is gone)"
    rd = (
        f"git range-diff {info['old_base'][:12]}..{old[:12]} "
        f"{info['new_base'][:12]}..{head[:12]}"
    )
    return f"round {n}, the whole diff, changed since {old[:12]} ({rd})"


def scope_line(meta, info, found):
    """(Scope line, passes) for this round, from facts() or the ScopeError it raised."""
    pr = meta.get("number")
    if isinstance(found, ScopeError):
        return f"Scope: unverified -- PR #{pr}: {found}", False
    head, mbase, files = found
    adds = sum(f[1] for f in files.values())
    dels = sum(f[2] for f in files.values())
    at = f"head {head[:12]}"
    words = round_words(info, head)
    stat = f"{len(files)} files +{adds} -{dels}"
    line = f"Scope: full -- PR #{pr} {words}; at {at}, merge base {mbase[:12]}: {stat}"
    return line, True


def base_tip(work):
    """The base tip fetch.sh pinned in base_head.txt (one sha), or ''."""
    try:
        return (
            (pathlib.Path(work) / "base_head.txt").read_text(encoding="utf-8").strip()
        )
    except OSError:
        return ""


def record(work, root):
    """fetch.sh: the round, the last round's open findings (prior.jsonl),
    range_diff.txt, and the Scope line with whether it is whole."""
    work = pathlib.Path(work)
    meta = json.loads((work / "pr_meta.json").read_text(encoding="utf-8"))
    try:
        rows = reviews(work)
        at_head = card_at_head(meta, rows)
        info = round_of(meta, rows, root)
    except ScopeError as exc:
        # No round can be counted (no list of reviews, or no login to read it by): the
        # run stops here.
        print(f"Scope: unverified -- PR #{meta.get('number')}: {exc}", file=sys.stderr)
        return 3
    if at_head is not None:
        # The head this card reviewed has not moved: a second card would count its round
        # again and drop the open findings its block carries. The run stops here.
        card, carried = at_head
        n = len(carried["open"])
        drops = f" and drop the {n} open finding(s) it carries" if n else ""
        print(
            f"Scope: refused -- PR #{meta.get('number')}: your newest review-pr card "
            f"({card.get('submitted_at')}) is at this head, "
            f"{meta['headRefOid'][:12]}: a second card would count its round "
            f"again{drops}; review again once the PR moves",
            file=sys.stderr,
        )
        return 4
    if info["round"] > 1 and not info.get("gone") and not info.get("reset"):
        try:
            source, head = attr_source(root, meta), meta["headRefOid"]
            (work / RANGE_DIFF).write_bytes(range_diff(root, source, info, head))
        except ScopeError as exc:
            # Both heads are here (round_of): git failing on them is no range-diff to
            # do without, and the run stops.
            print(
                f"Scope: unverified -- PR #{meta.get('number')}: {exc}", file=sys.stderr
            )
            return 3
    try:
        prior = prior_here(root, meta, rows, base_tip(work))
    except ScopeError as exc:
        print(f"Scope: unverified -- PR #{meta.get('number')}: {exc}", file=sys.stderr)
        return 3
    _panel.write_jsonl(work / _panel.PRIOR, prior)
    try:
        found = facts(work, root)
        # Read from the merge base's .gitattributes, never the head's: the PR does not
        # declare its own files data. A rename's or copy's source is read too: the
        # attribute is a path's, and a change is to both of its paths.
        attrs = depth_attrs(root, found[1], sorted(_paths_of(found[2])))
    except ScopeError as exc:
        found = exc
    line, whole = scope_line(meta, info, found)
    known = not isinstance(found, ScopeError)
    data = {
        "line": line,
        "whole": whole,
        "round": info,
        # The PR's files as git names them (None when git could not say): the one list
        # triage.py tiers and _panel.py scopes findings by, each with whether git reads
        # it as binary, the review-depth attribute (depth_attrs) of each of its paths
        # ({path: value}: the file's, and for a rename or copy its source's) and, for a
        # rename or copy, the path at the merge base it was made from (`from`; None
        # otherwise).
        "files": (
            {
                p: {
                    "status": st,
                    "additions": a,
                    "deletions": d,
                    "binary": b,
                    REVIEW_DEPTH: {q: attrs[q] for q in (p, src) if q is not None},
                    "from": src,
                }
                for p, (st, a, d, b, src) in sorted(found[2].items())
            }
            if known
            else None
        ),
        "head": found[0] if known else None,
        "merge_base": found[1] if known else None,
        # Where _panel.py checks that a finding's file and line exist.
        "root": str(pathlib.Path(root).resolve()),
        "base_tip": base_tip(work),
    }
    _panel.write_json(work / RECORD, data)
    print(line)
    return 0


# head-images' exit when git could not name the PR's files (fetch.sh goes on without
# head images); any other non-zero exit stops the fetch.
NO_FILES = 4


def head_images(work, dest):
    """Write each of scope.json's files at the PR's head (every status but git's `D`, a
    rename by its destination) under `dest`, as the blob git holds: no attribute, filter
    or config of the PR's or the checkout's converts it, and a symbolic link is a file
    holding its target. A path the head tree holds no blob at fails (ScopeError); a
    submodule is passed over. Exit NO_FILES when git could not name the files: 1 is
    Python's for an error nothing caught, a write that failed among them."""
    kept = json.loads((pathlib.Path(work) / RECORD).read_text(encoding="utf-8"))
    if kept.get("files") is None:
        return NO_FILES
    root, head = kept["root"], kept["head"]
    for path, change in kept["files"].items():
        if change["status"] == "D":
            continue
        found = entry(root, head, path)
        if found is None or found[1] not in ("blob", "commit"):
            raise ScopeError(f"{path!r} is in no blob at head {head}")
        if found[1] == "commit":
            continue
        out = pathlib.Path(dest) / path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(git(root, "cat-file", "blob", found[2]))
    return 0


def top_level_lines(reviews_rows, comments):
    """comments.txt's lines for the PR's reviews (reviews.jsonl, GraphQL's: the one
    record of them, which the round is counted from and the card links them by) and its
    top-level comments (pr_meta.json's): each with a body, whole, headed by its kind,
    its author's login and its GitHub id, the id a finding restating it names
    (`raised_by`)."""
    said = [("REVIEW", r.get("user"), r.get("node_id"), r) for r in reviews_rows]
    said += [
        ("COMMENT", (c.get("author") or {}).get("login"), c.get("id"), c)
        for c in comments
        if isinstance(c, dict)
    ]
    out = []
    for kind, login, rid, row in said:
        body = (row.get("body") or "").strip()
        if body:
            out.append(f"[{kind} {login or _panel.GHOST} id={rid or ''}]")
            out += [f"  {x}" for x in body.splitlines()]
    return out


def print_top_level(work):
    """fetch.sh: top_level_lines of reviews.jsonl and pr_meta.json's comments, printed."""
    try:
        meta = json.loads((pathlib.Path(work) / "pr_meta.json").read_text("utf-8"))
    except (OSError, ValueError) as exc:
        raise ScopeError(f"pr_meta.json unreadable: {exc}") from exc
    for line in top_level_lines(reviews(work), meta.get("comments") or []):
        print(line)
    return 0


def inline_lines(comments):
    """comments.txt's lines for the PR's inline comments (the REST API's rows): each one
    with a body, a bot's among them, whole, headed by its author's login and its GitHub
    id -- the id a finding restating it names (`raised_by`), as the top-level reviews
    and comments are headed. What is already said on the PR is none of it left out or
    cut."""
    out = []
    for c in comments:
        user = c.get("user") or {}
        body = (c.get("body") or "").strip()
        if not body:
            continue
        line = c.get("line") or c.get("original_line") or ""
        who = f"{user.get('login') or _panel.GHOST} id={c.get('id', '')}"
        out.append(f"[INLINE {who}] {c.get('path', '')}:{line}")
        out += [f"  {x}" for x in body.splitlines()]
    return out


def print_inline(work):
    """fetch.sh: inline_lines of review_comments.json, printed."""
    path = pathlib.Path(work) / "review_comments.json"
    try:
        comments = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ScopeError(f"review_comments.json unreadable: {exc}") from exc
    for line in inline_lines(comments):
        print(line)
    return 0


def meta_git(name, work, root):
    """fetch.sh's `attr-source` (attr_source, printed) and `pr-diff` (pr_diff, written to
    stdout) of the PR in WORK's pr_meta.json."""
    try:
        meta = json.loads((pathlib.Path(work) / "pr_meta.json").read_text("utf-8"))
        if name == "attr-source":
            print(attr_source(root, meta))
        else:
            sys.stdout.buffer.write(pr_diff(root, meta))
    except (OSError, ValueError, ScopeError) as exc:
        print(f"{name}: {exc}", file=sys.stderr)
        return 3
    return 0


def round_commits(work):
    """Every commit the round reads, sorted (fetch.sh fetches each): the merge target
    (base_head.txt), the PR's base and head as the metadata names them, each head a
    review was posted on, and the base tip the newest block's lines on the base side
    are at (prior_here)."""
    meta = json.loads((pathlib.Path(work) / "pr_meta.json").read_text(encoding="utf-8"))
    rows = reviews(work)
    data = newest_block(meta, rows) or {}
    oids = [base_tip(work), meta.get("baseRefOid"), meta.get("headRefOid")]
    oids += [r.get("commit_id") for r in rows] + [data.get("base")]
    return sorted({o for o in oids if isinstance(o, str) and o})


def main(argv):
    """reviews <work> | commits <work> | held <root> <oid> | record <work> <root> |
    head-images <work>
    <dest> | comments <work> | inline <work> | attr-source <work> <root> | pr-diff
    <work> <root>."""
    _panel.git_stdio()
    if len(argv) == 3 and argv[0] in ("attr-source", "pr-diff"):
        return meta_git(*argv)
    for step, run in (("comments", print_top_level), ("inline", print_inline)):
        if len(argv) == 2 and argv[0] == step:
            try:
                return run(argv[1])
            except ScopeError as exc:
                print(f"{step}: {exc}", file=sys.stderr)
                return 3
    if len(argv) == 2 and argv[0] == "reviews":
        try:
            return save_reviews(argv[1])
        except ScopeError as exc:
            print(f"Scope: unverified -- {exc}", file=sys.stderr)
            return 3
    if len(argv) == 3 and argv[0] == "held":
        try:
            return 0 if is_commit(argv[1], argv[2]) else 1
        except ScopeError as exc:
            print(f"held: {exc}", file=sys.stderr)
            return 3
    if len(argv) == 2 and argv[0] == "commits":
        try:
            print("\n".join(round_commits(argv[1])))
        except ScopeError as exc:
            print(f"Scope: unverified -- {exc}", file=sys.stderr)
            return 3
        return 0
    if len(argv) == 3 and argv[0] == "record":
        return record(argv[1], argv[2])
    if len(argv) == 3 and argv[0] == "head-images":
        try:
            return head_images(argv[1], argv[2])
        except ScopeError as exc:
            print(f"head images: {exc}", file=sys.stderr)
            return 3
    print(main.__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
