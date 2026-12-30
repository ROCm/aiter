# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The panel: finders' findings, verifiers' ballots, and the verdict they make.

A finder (one agent following SKILL.md, or the interactive reviewer) writes three JSON
files. `card.json` is {"what": "...", "validation": {...}}: the facts of the Validation
line, which the panel renders (validation_problem, validation_line): the CI jobs read
at this head, and the author's report of a run (the PR's numbers, at the commit they
name), or why there is none; nothing here runs one. `findings.jsonl` is one object a
finding:

    {"file": "atom/x.py", "side": "head", "line": 12, "sev": "warn", "class": "K3",
     "basis": "verified", "problem": "...", "action": "Author must ...",
     "refutation": "what was opened to kill it, and what it said", "via": "atom/y.py"}

`refutation` is the finder's own reasoning (SKILL.md Step 7.6): union checks it and
leaves it out of union.jsonl, so no reader sees it.

`side` names the tree the line is in: the PR's head, or -- for a K3 caller the base
gained, which no line of the diff shows, and for nothing else -- the base tip.
`steps.json` holds Steps 1a, 2, 4, 5, 6 and 7.5 as data: {"priors": {open id: {"disposition":
fixed|still_open|withdrawn, "why"}}, "answers": {"Q1".."Q5", "Q7.5"}, "diagnostic":
{"1".."6"}, "core_files": {path: {"status", "why"}}, "ledger": {rule id:
{"verdict": FIRE|FILED|CLEAR|N/A|UNCHECKED, "why", "finding"?}}}: FILED is a rule that
applies whose defect is filed under another class, `finding` that finding's line in
the same finder's findings.jsonl. `priors` holds exactly the ids of prior.jsonl, the
last round's open findings: `why` is the evidence a fixed one is fixed, the reason one
is withdrawn, or what still holds. A disposition decides nothing and no verifier sees
it: it is the finder's record that it re-checked each one, and the readers re-check
them themselves.

Every value a model wrote is checked for its type here, at the one place each file is
read: a text field is one line of at most MAX_FIELD characters, `line` an int (never a
bool) within the file at its side's tree, `sev`, `class`, `side`, `status`,
`verdict` and `disposition` one of a fixed set (`class` one of the rules derived for
this PR, rules.json), `file` a path of that tree, or the PR text. A finding is in scope,
every round alike, when its file is one of the PR's (scope.json `files`, git's list),
or, for a K2, K3 or K8 site, its `via` names one (out_of_scope).
A finding needs its class ruled FIRE, a ledger FIRE an accepted finding of that
class, and a ledger FILED the line of an accepted finding in its `finding`; a ledger
UNCHECKED is a check the finder did not finish. Union never reads a field of a line it rejected, and stops on any rejection --
a rejected line, a FIRE or FILED with no accepted finding, an UNCHECKED rule -- naming
each, writing nothing: what nobody checked is the operator's to finish, never a
verdict on the card. `core_files` holds an entry for each backbone file (TIER1 or
TIER2 in rules.json `tiers`, triage.py's alone: no finder restates a tier). Every
object a model writes holds exactly its keys (keys_problem): steps.json the sections
and entries the skeleton wrote, a ledger entry's `finding` only on FILED, a finding
line, a ballot row and card.json their own fields; a key nothing
reads is refused, never dropped unseen.
Nothing here parses text: the files are read with json.loads and git answers which
files exist; the hidden block of a posted review is the text after its one fixed
marker.

What the agents wrote is read through read_bytes: never through a link, only a regular
file, at most MAX_FILE bytes. The run's facts (scope.json, rules.json, pr_meta.json,
prior.jsonl, written by fetch.sh before any review step), union.jsonl and the seats are
this module's and fetch.sh's; a reader writes only its own seat. A run is a directory
holding fetch.sh's RUN_MARK, and its stage (stage_of) is told by the file each step
before writes last: ARTIFACTS once the fetch has finished, the union and panel.json once
`union` has run. Each step runs at its stages alone (STEP_STAGES): fetch.sh's own
(skeleton, artifacts) only while it fetches, the others only after.

A finder cites what the run holds, never retypes it: a Validation run the CI jobs it
read by check run id (ci/check_runs.json), the author's commit as git names it and
their numbers as a quote of where they said them, a finding's `raised_by` the ids of
the comments already on the PR it restates. union checks each reference against the
run's facts; the card renders the fact.

Each stage owns its outputs and deletes them, and every later stage's, on entry, before
any check, the last stage's first: `gate` card.md, verdict.json and panel_tally.json,
`seat` the gate's, `union` those, the seats, panel.json and union.jsonl. Each file it writes is written
whole or not at all (write_whole), a seat made whole and renamed into place. So a stage
that refuses or crashes leaves nothing of an earlier run, nor a file cut short, for the
next stage to read.

`union` takes the finders by name (FINDERS: every one the run holds, or those named),
each once, and reads each once: one whose card.json or steps.json is unreadable or
incomplete is dropped, and then union exits red and writes nothing, so the gate has no
union to decide from; so does any rejected line. It writes union.jsonl and
panel.json (the finders' names and what FILED rules name); the gate trusts neither: it makes both again from the finders
panel.json names (collect, the code union runs) and refuses unless they, and every
seat's copy of union.jsonl, are those bytes. A line of prior.jsonl that is not an
object with a text id is refused, never skipped. Each kept finding gets the id
`r<round>.<finder>.<line>`, the finder's number its place among the finders union took
(the order union was given them, FINDERS' by default); nothing is merged here. Each open finding of the last round joins the
union too, as it was carried (`"prior": true`). Nothing of a finder's reasoning
(`refutation`, steps.json) is in the union. `seat` makes a verifier's own directory
with only what a verifier reads. Each verifier writes `ballot.jsonl`, one {"id", "vote":
SURVIVED|KILLED, "why", "sev"?, "sev_why"?, "duplicate_of"?, "wrong"?} a finding;
a ballot with any line that is no vote, that stops short of a finding, that keeps a
finding as the duplicate of one it kills, or that cannot be read, is no ballot at all,
and the gate takes no card without it.

`gate <work>` takes every seat under WORK/seats (union wipes them), reads every file it
decides from once, in one invocation, and decides from those bytes; any error ends in
not_run. A finding is posted on a majority of the seats SURVIVED, at the severity
those SURVIVED votes give (severity_of: their median, an even split the finder's own
way, always decided); killed on a
majority KILLED; otherwise undecided, and the gate stops (NO MAJORITY: seat another
reader) -- the vote alone ever waits for a reader. A finding a majority
of its SURVIVED votes marks `duplicate_of` another folds into it only when that one is
posted; the group takes the highest of its survivors' severities. An
open finding
of the last round is decided by the same vote: still open on a majority SURVIVED, at
the severity it was carried with; closed on a majority KILLED, the card naming it;
short of a majority, undecided, as a new one. No reader's words are on the card (a
vote's `why` is its record in the seat's ballot.jsonl): one seat's words are no
panel's. A part of a kept finding's account any of those keeping it marks wrong is
shown under it in the panel's words with how many of them do (wrong_counts): a note
for the author, which decides nothing and is not carried. A new finding that would
be posted but restates one still open is a repeat: that one is carried, not posted
again, at the highest of its own severity and the repeats' -- save an inferred one,
which a verified restatement supersedes (fold_hosts). Ids
are unique: `union` and `gate` refuse a union in which two findings share one. A
finding is shown where decide places it (shown_as): itself, or under the finding it
folded into, whose line says what the group says beside it (annotate: the comments any
of them restates, each fold's place); each list on the card is most
severe first, and the Nit cap cuts a Nit whole, with what folded into it. The card
lists the open ones apart from the new findings, counted in the Review line by their
severity, and the hidden block holds them for the next round. The verdict is one the
author can act on: lgtm, needs_work or block by the findings, a pre-existing one
counted apart; or split when there are none in round 1 of a diff beyond one review
pass (rules.json `one_pass`). Only when every check passes (the union union makes now,
every seat voted, the scope is whole, the whole card within BODY_CAP, nothing cut)
does it render card.md, every model field a code span (code), and write
verdict.json, with the Scope line scope.json recorded; a refusal, or a write that
fails, leaves neither.
"""

import collections
import json
import os
import pathlib
import re
import shutil
import stat
import subprocess
import sys

SEVERITY = {"red": "🔴", "warn": "⚠️", "nit": "📝", "pre-existing": "📝 Pre-existing:"}
# Least to most severe.
RANK = ("pre-existing", "nit", "warn", "red")
IMPORTANT = ("red", "warn")
# A finding's text fields, each required, and the optional ones: what the readers see.
# `raised_by` lists the ids of the reviews and comments already on the PR the finding
# restates (raised_problem).
TEXT = ("file", "sev", "class", "problem", "action")
OPTIONAL_TEXT = ("via",)
SIDES = ("head", "base")
# What a finding rests on: `verified`, traced to the code or the run at its place, or
# `inferred`, nothing shown at its line (an estimate, an intent) it asks the author
# about -- never Important (SKILL.md Step 7.6a, "Severity").
BASES = ("verified", "inferred")
INFERRED_IS_NO_IMPORTANT = (
    "an inferred finding is never Important: show the break at its place "
    "(basis verified), or rank it nit"
)
FIELDS = (*TEXT, *OPTIONAL_TEXT, "basis", "raised_by", "side", "line")
# The finder's own reasoning (Step 7.6), required of a finding line and never in the
# union: a reader votes without it.
REFUTATION = "refutation"
# The keys every finding holds: a finding missing one is told which.
REQUIRED = (*TEXT, "basis", "side", "line", REFUTATION)
# One field longer than this is not a finding line; GitHub caps a whole review at 65536.
MAX_FIELD = 2000
# No file an agent writes and this module reads is larger than this.
MAX_FILE = 4 << 20
VOTES = ("SURVIVED", "KILLED")
# What a reader keeping a finding may mark wrong in its account (a ballot's `wrong`),
# and the panel's own words on the card where any of its keepers do, with how many of
# them (wrong_counts): the defect holds, a detail of what the finding says of it does
# not -- a note for the author, which decides nothing and is not carried.
WRONG = {
    "place": "its file:line is off",
    "problem": "a detail of its problem is wrong",
    "action": "its Action is wrong in part",
}
# A PR-text finding has no repo path and no line; it is in every round's scope.
PR_TEXT = ("PR title", "PR body")
# Classes whose site is outside the diff by definition (_rules_data K2, K3, K8): such a
# site is taken when `via` names the file of the PR that makes it wrong.
OUTSIDE = ("K2", "K3", "K8")
# The one class whose site may be on the base tip: a caller the base gained (_rules_data K3).
BASE_SIDE = "K3"
ANSWERS = ("Q1", "Q2", "Q3", "Q4", "Q5", "Q7.5")
CHECKS = ("1", "2", "3", "4", "5", "6")
TIERS = ("TIER1", "TIER2", "TIER3")
STATUSES = ("COVERED", "GAP", "N/A")
# UNCHECKED: a rule the finder could not finish checking -- said so, never ruled CLEAR
# on someone else's word; it stops union until that finder finishes it (read_finder).
LEDGER = ("FIRE", "FILED", "CLEAR", "N/A", "UNCHECKED")
# steps.json's sections, each as the skeleton writes it.
STEP_SECTIONS = ("priors", "answers", "diagnostic", "core_files", "ledger")
DISPOSITIONS = ("fixed", "still_open", "withdrawn")
MAX_NITS = 3
# The before-merge list (rules.json `process`, the project's process rules): how many of
# its items the card lists one line each, the rest counted; every item is in full in the
# collapsed block under it.
MAX_BEFORE_MERGE = 5
BEFORE_MERGE_ACTION = 200
# From this round an Important finding still open asks for another approach.
ROUND_CAP = 4
FINDINGS = "findings.jsonl"
CARD = "card.json"
STEPS = "steps.json"
FINDER_FILES = (CARD, STEPS, FINDINGS)
# The finders' directories, by name: the one list the skeleton makes them from and every
# step names a finder by (SKILL.md Step 0: two, or one).
FINDERS = ("finder-a", "finder-b")
UNION = "union.jsonl"
PANEL = "panel.json"
TALLY = "panel_tally.json"
VERDICT = "verdict.json"
CARD_MD = "card.md"
PRIOR = "prior.jsonl"
SCOPE = "scope.json"
RULES = "rules.json"
META = "pr_meta.json"
REQUIREMENT = "validation_requirement.json"
# The PR's inline comments, as GitHub's REST API returned them (fetch.sh pr_reviews).
INLINE = "review_comments.json"
# The PR's reviews, one row each, as _scope.rows_from_graphql maps GraphQL's pages.
REVIEWS = "reviews.jsonl"
# The login GitHub shows for a deleted account, whose reviews and comments the API
# returns with no author: comments.txt heads them by it, and `raised_by` cites them.
GHOST = "ghost"
# The CI jobs at the head, GitHub's check-runs pages as returned (fetch.sh): in every
# run, a fetch that could not list them failing (FETCHED).
CHECK_RUNS = "ci/check_runs.json"
SEATS = "seats"
# What each stage writes, the last stage's first; a stage deletes its own and every
# later stage's on entry, in this order, so what is left after a failed delete is
# never a later stage's output without the earlier one it was made from.
GATE_OUT = (CARD_MD, VERDICT, TALLY)
UNION_OUT = (*GATE_OUT, SEATS, PANEL, UNION)
# The fields of a finding the hidden block carries to the next round.
CARRIED = (
    "id",
    "file",
    "side",
    "line",
    "sev",
    "class",
    "basis",
    "problem",
    "action",
    "raised",
    # Whether the card that carried it showed it: a Nit the cap cut is carried unshown,
    # and the next card says so where it lists it still open (still_line). A block
    # without it is an earlier gate's, which showed all it carried.
    "shown",
)
# A carried finding's problem, and the card line of one still open or closed, is cut to
# this many characters: the open findings ride in every later review's body.
CARRY_PROBLEM = 300
# An author's quote is shown on the Validation line cut to this many characters: the
# fact is its whole lines (quote_span), which the source holds; the line stays readable.
QUOTE_SHOWN = 160
# Of the facts every finder states, the Validation line shows at most this many of each
# kind and counts the rest, so it stays readable however many the finders read; a fact
# not every finder states is always shown (validation_line).
SHOWN = {
    "that did not pass": 10,
    "that passed": 3,
    "author's report(s) every finder quotes": 2,
}
# GitHub refuses a review body over 65536 characters, and with it the whole review.
BODY_CAP = 60000
# What the vote makes of an open finding of the last round, by its own outcome.
PRIOR_OUTCOME = {"posted": "open", "killed": "closed", "undecided": "undecided"}
# The outcome an open finding of the last round stays open under: carried, folded
# into, and repeated, alike. An undecided one stops the gate (NO MAJORITY).
STANDING = ("open",)
BALLOT = "ballot.jsonl"
# The hidden block the next round reads with json.loads (_scope.py): an HTML comment
# GitHub does not render, the last thing in the posted review.
CARRY = "<!-- review-pr:"
CARRY_END = " -->"
# A verifier's seat: union.jsonl, a copy of every fact fetch.sh wrote (its own list,
# ARTIFACTS: the CI evidence a K5 finding quotes included -- copied, never linked, so no
# seat can change what another reads), and the two trees -- never a finder's file.
# fetch.sh writes ARTIFACTS last, whole: a run holding it is a fetch that finished
# (is_fetched).
ARTIFACTS = "artifacts.txt"
# A seat made after a gate stopped at NO MAJORITY: the ids of the findings that gate left
# undecided, the only ones this seat votes on. The others the earlier seats decided, and
# no later vote can move them; a reader asked to read them all ran out of time on a large
# PR before writing a ballot (BALLOT NOT TAKEN).
VOTE_ON = "vote_on.json"
# A run's mark: fetch.sh writes it into the directory it takes, before anything else and
# never on ARTIFACTS, so no seat holds one (is_work).
RUN_MARK = "review-pr.run"
SEAT_TREES = ("head", "merge-target")
# A seat's or a finder directory's name: each is shown in the Panel line as it is.
NAME = re.compile(r"[A-Za-z0-9_-]+")


class PanelError(Exception):
    """A finder's or the run's files are missing or malformed; the message says how."""


class RunFactsError(PanelError):
    """git failing to answer of the run's own clone while a finder's file is checked:
    the run's to fix, never the finder's (check, collect)."""


# Every error the gate can meet reading what agents and git wrote (a JSON value of a
# type nothing checked, text that is no UTF-8, JSON nested past the recursion limit):
# each ends in not_run, never a traceback beside an earlier card.
REFUSALS = (PanelError, OSError, ValueError, TypeError, LookupError, RuntimeError)


class GitError(Exception):
    """git could not answer; the message names the command, `status` is git's exit."""

    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def git(root, *args, stdin=None):
    """stdout of git in `root`, with no system or global config and no inherited
    GIT_* variable, so the caller's environment cannot change what it prints."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, LC_ALL="C")
    proc = subprocess.run(
        ["git", "-C", str(root), *args],
        input=stdin,
        capture_output=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        raise GitError(
            f"git {args[0]} failed: {err[0] if err else proc.returncode}",
            proc.returncode,
        )
    return proc.stdout


def tree_entry(root, rev, path):
    """(mode, type, oid) of what the tree of `rev` lists at exactly `path` (git
    ls-tree, the path literal), or None where it lists nothing there -- a directory's
    child is not the directory, so the name listed must be `path` itself. A tree names
    no path with an empty, `.` or `..` part (an absolute one among them) or a NUL.
    GitError where git cannot answer."""
    if "\0" in path or {"", ".", ".."} & set(path.split("/")):
        return None
    try:
        name = os.fsencode(path)
    except UnicodeEncodeError:
        return None
    listed = git(root, "ls-tree", "-z", rev, "--", f":(literal){path}")
    info, _, listed_name = listed.split(b"\0")[0].partition(b"\t")
    if listed_name != name:
        return None
    mode, kind, oid = info.decode().split(" ")
    return mode, kind, oid


# A symbolic link's mode in a git tree: a blob, but its text is a path, no file's.
SYMLINK = "120000"
# The links one path may pass through before it reaches nothing, as Linux's ELOOP.
MAX_LINKS = 40


def resolved_path(root, rev, path):
    """The path the tree of `rev` holds that `path` reaches, each symbolic link along
    it followed as the filesystem follows it (its text a path from the link's
    directory), or None where it reaches nothing in the tree: a part listed nowhere, or
    no directory with anything after it, a link to nothing (empty text included), one
    leaving the tree, or more than MAX_LINKS links. GitError where
    git cannot answer."""
    todo, done, links = path.split("/"), [], 0
    while todo:
        part = todo.pop(0)
        if part in ("", "."):
            continue
        if part == "..":
            if not done:
                return None
            done.pop()
            continue
        found = tree_entry(root, rev, "/".join([*done, part]))
        if found is None:
            return None
        if found[0] != SYMLINK:
            # A part anything follows -- a name, "/", "." or ".." -- is a directory.
            if todo and found[1] != "tree":
                return None
            done.append(part)
            continue
        links += 1
        target = os.fsdecode(git(root, "cat-file", "blob", found[2]))
        if links > MAX_LINKS or not target or target.startswith("/"):
            return None
        todo = [*target.split("/"), *todo]
    return "/".join(done) or None


def file_oid(root, rev, path):
    """The blob of the regular file the tree of `rev` lists at `path` (tree_entry), or
    None: a directory, a submodule and a symbolic link are no file -- a finding's line
    is never on a link's text, nor is a module read from one: _scope's readers of a
    file's text ask this. A place is no text (Round.line_count: a link is a file with
    no lines)."""
    found = tree_entry(root, rev, path)
    if found is None or found[1] != "blob" or found[0] == SYMLINK:
        return None
    return found[2]


def read_bytes(path, name=None):
    """A file's bytes, opened without following a link, and only a regular file of at
    most MAX_FILE bytes. A refusal names it `name`, by default the file's own name."""
    name = name or pathlib.Path(path).name
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        raise PanelError(f"{name}: {exc.strerror}") from exc
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise PanelError(f"{name} is not a regular file")
    with os.fdopen(fd, "rb") as fh:
        data = fh.read(MAX_FILE + 1)
    if len(data) > MAX_FILE:
        raise PanelError(f"{name} is over {MAX_FILE} bytes")
    return data


def read_json(path):
    try:
        return json.loads(read_bytes(path).decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        # RecursionError: nesting deeper than json.loads parses is no JSON a run uses.
        raise PanelError(f"{pathlib.Path(path).name}: {exc}") from exc


def jsonl(path):
    """[(line number, object or None)] of a JSON-lines file; None for a bad line, one
    that is no UTF-8 among them: the bytes are split at each newline before any is
    decoded, so a bad line costs that line alone."""
    rows = []
    for n, raw in enumerate(read_bytes(path).split(b"\n"), 1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw.decode("utf-8"))
        except (ValueError, RecursionError):
            row = None
        rows.append((n, row if isinstance(row, dict) else None))
    return rows


def jsonl_bytes(rows):
    """`rows` as JSON lines (json_bytes's encoding)."""
    return "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in rows).encode()


def write_whole(path, data):
    """`data` (bytes) at `path`, whole or not at all: written beside it under a name no
    step reads, then renamed over it, so a write cut short (a kill, a full disk) never
    leaves a file the next step takes for finished."""
    path = pathlib.Path(path)
    part = path.with_name(f".{path.name}.part-{os.getpid()}")
    try:
        part.write_bytes(data)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def write_jsonl(path, rows):
    """`rows` written as jsonl_bytes."""
    write_whole(path, jsonl_bytes(rows))


def json_bytes(data):
    """Every JSON file the skill writes, ASCII: a path is git's bytes, read with
    surrogateescape (_scope.fields), and a name that is no UTF-8 holds lone surrogates
    no UTF-8 writer encodes; `\\udcXX` escapes keep them, and json.loads gives them back
    as the same string."""
    return (json.dumps(data, indent=1, ensure_ascii=True) + "\n").encode()


def write_json(path, data):
    """`data` written as json_bytes."""
    write_whole(path, json_bytes(data))


def text(value):
    """A non-empty string of at most MAX_FIELD characters that no line splitter breaks:
    the card and the posted review are built line by line, so a newline in a field
    would forge a line."""
    return (
        isinstance(value, str)
        and bool(value.strip())
        and len(value) <= MAX_FIELD
        and value.splitlines() == [value]
    )


def keys_problem(obj, required, optional=()):
    """Why the object `obj` does not hold exactly its keys, or '': every one of
    `required`, any of `optional`, and nothing else. A key a model misspelled or added is
    refused where it is read, never dropped unseen."""
    lacks = [k for k in required if k not in obj]
    extra = sorted(k for k in obj if k not in (*required, *optional))
    if lacks:
        return f"lacks {', '.join(lacks)}"
    return f"holds {', '.join(map(repr, extra))}, which nothing reads" if extra else ""


def plain_name(name):
    """Whether `name` is letters, digits, `_` and `-` alone (NAME): a name the Panel
    line shows needs no escaping, and a seat's is one directory under WORK/seats."""
    return isinstance(name, str) and NAME.fullmatch(name) is not None


def code(value):
    """`value` as one inline code span, the one way any text a model, a PR or git wrote
    reaches a posted body: GitHub parses no markdown in a code span and does no reference
    processing there (no mention, issue or commit reference, autolink or URL), so it is
    shown as it is but for backticks, which the fence outruns (one more than its longest
    run), padded with a space where it begins or ends with one, and line breaks, each a
    space (a line break would end the span's line and let the next open a block). A path
    that is no UTF-8 (git_stdio) shows its bytes as `\\udcXX`: a posted body is UTF-8.
    """
    shown = " ".join(value.encode("utf-8", "backslashreplace").decode().splitlines())
    fence = "`" * (max(map(len, re.findall("`+", shown)), default=0) + 1)
    pad = " " if shown[:1] == "`" or shown[-1:] == "`" else ""
    return f"{fence}{pad}{shown}{pad}{fence}"


def git_stdio():
    """stdout and stderr of a script that prints the PR's paths: a path read with
    surrogateescape (_scope.fields) is written back as the bytes git named it by, never
    a UnicodeEncodeError."""
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="surrogateescape")


def short(value, limit):
    """`value` cut to at most `limit` characters at a word, with an ellipsis when cut."""
    if len(value) <= limit:
        return value
    return value[:limit].rsplit(" ", 1)[0] + "…"


def carried_fields(finding, shown=None):
    """The fields of a finding the hidden block carries, its problem and Action cut to
    CARRY_PROBLEM characters (the next round's readers vote on both); `raised`
    (annotate) only where it names a comment (it rides
    in every later review's body); `shown`, whether this card shows it, where given."""
    keep = {k: finding.get(k) for k in CARRIED if k != "raised" or finding.get(k)}
    if shown is not None:
        keep["shown"] = shown
    for k in ("problem", "action"):
        if isinstance(keep[k], str):
            keep[k] = short(keep[k], CARRY_PROBLEM)
    return keep


def carried_problem(row):
    """Why one open finding a hidden block carries is none a gate could have carried,
    or '': exactly CARRIED's keys (`raised` only where it names a comment, `shown`
    where the gate that carried it wrote one), each value
    one a finding holds -- text, an enum, a line or none -- and an inferred one never
    Important. Its class is text, read by no step: the rule it named may since have
    been removed or changed. The one check of a carried finding: a block that holds
    one that fails is no block (_scope.block), and prior.jsonl holding one is refused
    (Round)."""
    if not isinstance(row, dict):
        return "not an object"
    optional = ("raised", "shown")
    keys = keys_problem(row, [k for k in CARRIED if k not in optional], optional)
    if keys:
        return keys
    bad = [k for k in ("id", "file", "class", "problem", "action") if not text(row[k])]
    if bad:
        return f"{bad[0]} is not one line of text"
    for k, allowed in (("side", SIDES), ("sev", SEVERITY), ("basis", BASES)):
        if row[k] not in allowed:
            return f"{k} {row[k]!r} is not one of {', '.join(allowed)}"
    line = row["line"]
    if line is not None and (type(line) is not int or line < 1):
        return f"line {line!r} is neither a line number nor null"
    if row["file"] in PR_TEXT and (line is not None or row["side"] != "head"):
        return "the PR text is the head's, with no line"
    if type(row.get("shown", True)) is not bool:
        return f"shown {row['shown']!r} is not true or false"
    raised = row.get("raised", [])
    if not isinstance(raised, list) or not all(
        isinstance(r, dict) and text(r.get("login")) for r in raised
    ):
        return "raised is not a list of comments, each with its author's login"
    if row["basis"] == "inferred" and row["sev"] in IMPORTANT:
        return INFERRED_IS_NO_IMPORTANT
    return ""


def prior_problem(row):
    """Why one line of prior.jsonl is no open finding a block carried, or '': a carried
    one (carried_problem), followed to this run's trees, with `changed: true` where the
    code at its line changed since that block (_scope.followed) and no other key."""
    if not isinstance(row, dict) or "changed" not in row:
        return carried_problem(row)
    if row["changed"] is not True:
        return f"changed {row['changed']!r} is not true"
    return carried_problem({k: v for k, v in row.items() if k != "changed"})


def distinct(rows, where):
    """PanelError when two rows share an id: a vote, a fold and the carried block are
    keyed by id, so a shared one would decide two findings as one."""
    seen = collections.Counter(r["id"] for r in rows)
    twice = sorted(fid for fid, n in seen.items() if n > 1)
    if twice:
        raise PanelError(f"{where}: id(s) {twice} name more than one finding")


def commit_of(root, oid):
    """`oid` when it is the full object name of a commit in `root`, as git rev-parse
    --verify answers for it; PanelError otherwise -- an abbreviation, a ref name, a
    tree, anything git does not resolve to that very name."""
    try:
        got = git(
            root, "rev-parse", "--verify", "--end-of-options", f"{oid}^{{commit}}"
        )
    except (GitError, OSError) as exc:
        raise PanelError(f"{oid!r} is not a commit in {root}: {exc}") from exc
    if got.decode().strip() != oid:
        raise PanelError(f"{oid!r} is not the full name of a commit in {root}")
    return oid


def comments_of(reviews, meta, inline):
    """Every review and comment already on the PR, by its GitHub id (as comments.txt
    heads it): {id: {"login", "url", "body"}} -- a review of reviews.jsonl (`node_id`,
    `user`, `url`: GraphQL's, the one record of the reviews), a comment of
    pr_meta.json (`id`, `author.login`, `url`), an inline comment of
    review_comments.json (`id`, `user.login`, `html_url`), bots' among them, and a
    deleted account's by GitHub's name for it (GHOST). A
    finding's `raised_by` names one of these ids, the card showing its author and link
    from here; an author's numbers quote one's `body` (Round.said)."""
    out = {}
    for r in reviews:
        if isinstance(r, dict) and r.get("node_id") is not None:
            out[str(r["node_id"])] = (r.get("user"), r.get("url"), r.get("body"))
    for r in meta.get("comments") or ():
        if isinstance(r, dict) and r.get("id") is not None:
            login = (r.get("author") or {}).get("login")
            out[str(r["id"])] = (login, r.get("url"), r.get("body"))
    if not isinstance(inline, list):
        raise PanelError(f"{INLINE} is not a list of comments")
    for c in inline:
        if isinstance(c, dict) and c.get("id") is not None:
            login = (c.get("user") or {}).get("login")
            out[str(c["id"])] = (login, c.get("html_url"), c.get("body"))
    return {
        k: {
            "login": login if text(login) else GHOST,
            "url": url,
            "body": body if isinstance(body, str) else "",
        }
        for k, (login, url, body) in out.items()
    }


def jobs_at(pages, head):
    """The CI jobs at `head` that finished, by GitHub's check run id: {id: {"name",
    "conclusion", "url"}}, from ci/check_runs.json's pages as GitHub returned them
    (every run holds them). A Validation line's run names these ids, and the card
    shows each job's name, conclusion and link from here."""
    out = {}
    for page in pages if isinstance(pages, list) else ():
        runs = page.get("check_runs") if isinstance(page, dict) else None
        for r in runs if isinstance(runs, list) else ():
            if not isinstance(r, dict) or type(r.get("id")) is not int:
                continue
            if r.get("head_sha") == head and r.get("status") == "completed":
                out[r["id"]] = {
                    "name": r.get("name"),
                    "conclusion": r.get("conclusion"),
                    "url": r.get("details_url"),
                }
    return out


def resolve_commit(root, sha):
    """The full name of the one commit git in `root` resolves `sha` to (an abbreviation
    git expands unambiguously counts), or None: no such commit in the run's clone, as
    git answers it (exit 1); git failing to answer is RunFactsError."""
    try:
        got = git(
            root,
            "rev-parse",
            "--verify",
            "--quiet",
            "--end-of-options",
            f"{sha}^{{commit}}",
        )
    except GitError as exc:
        if exc.status == 1:
            return None
        raise RunFactsError(f"git could not resolve {sha!r}: {exc}") from exc
    except OSError as exc:
        raise RunFactsError(f"git could not resolve {sha!r}: {exc}") from exc
    return got.decode().strip()


def is_ancestor(root, commit, of):
    """Whether `commit` is `of` or on its history (git merge-base --is-ancestor, which
    answers no by exit 1); git failing to answer is RunFactsError."""
    try:
        git(root, "merge-base", "--is-ancestor", commit, of)
    except GitError as exc:
        if exc.status == 1:
            return False
        raise RunFactsError(f"git could not order {commit} and {of}: {exc}") from exc
    except OSError as exc:
        raise RunFactsError(f"git could not order {commit} and {of}: {exc}") from exc
    return True


def login_key(login):
    """A GitHub login as GitHub compares logins, without regard to case: the one key
    a login is compared by (a card's author in _scope.own_cards)."""
    return login.casefold()


class Round:
    """What a finding is checked against, each file read once: this round (scope.json,
    from _scope.py: the round, the PR's files, the Scope line), the rules and each PR file's
    tier derived for this PR (rules.json, triage.py), the PR (pr_meta.json), the last
    round's open findings (prior.jsonl), and the head and base tip in the repository
    scope.json names."""

    def __init__(self, work):
        work = pathlib.Path(work)
        self.kept, self.facts, self.meta = (
            read_json(work / n) for n in (SCOPE, RULES, META)
        )
        try:
            self.number = self.kept["round"]["round"]
            self.root = self.kept["root"]
            self.trees = {
                "head": self.meta["headRefOid"],
                "base": self.kept["base_tip"],
            }
            self.rules, self.tiers = self.facts["rules"], self.facts["tiers"]
        except (KeyError, TypeError) as exc:
            raise PanelError(f"{SCOPE}, {RULES} or {META} lacks {exc}") from exc
        if type(self.number) is not int or self.number < 1:
            raise PanelError(f"{SCOPE}: round {self.number!r} is not a round")
        for tree in self.trees.values():
            commit_of(self.root, tree)
        if not (isinstance(self.rules, list) and all(map(text, self.rules))):
            raise PanelError(f"{RULES}: rules is not a list of rule ids")
        # What the card shows of the run's facts: each one line, or absent.
        for name, value in (
            (f"{SCOPE} line", self.kept.get("line")),
            (f"{RULES} coverage", self.facts.get("coverage")),
        ):
            if value is not None and not text(value):
                raise PanelError(f"{name} is not one line of text")
        if type(self.meta.get("number")) is not int:
            raise PanelError(f"{META}: number is not a number")
        # Whether one review pass covers the diff (triage.py coverage_of): None when
        # triage could not derive it.
        one_pass = self.facts.get("one_pass")
        if one_pass not in (True, False, None):
            raise PanelError(f"{RULES}: one_pass is not true, false or null")
        # A split is asked for once, by the first review of a diff beyond one pass:
        # later rounds hold the author to what that review found, never to a new ask.
        self.asks_split = one_pass is False and self.number == 1
        # The PR's files are scope.json's, git's list (_scope.py); None when git could
        # not name them, and then the file-scope and backbone-entry checks cannot run.
        # triage.py tiers exactly those paths, or none when its derivation failed.
        files = self.kept.get("files")
        if files is not None and not (
            isinstance(files, dict) and all(isinstance(p, str) and p for p in files)
        ):
            raise PanelError(f"{SCOPE}: files is not a map of path to its change")
        if self.tiers is not None and not (
            isinstance(self.tiers, dict)
            and all(t in TIERS for t in self.tiers.values())
            and set(self.tiers) == set(files or ())
        ):
            raise PanelError(
                f"{RULES}: tiers is not a tier for each of {SCOPE}'s files"
            )
        self.files = None if files is None else list(files)
        # The project's process rules (rules.json `process`, triage's): a finding of one
        # is a before-merge item of the card, not a line of its own. Absent, none is.
        process = self.facts.get("process") or []
        if not (isinstance(process, list) and all(map(text, process))):
            raise PanelError(f"{RULES}: process is not a list of rule ids")
        self.process = frozenset(process)
        self.backbone = [p for p, t in (self.tiers or {}).items() if t != "TIER3"]
        # What a finding or a Validation line references by id, as the run holds it.
        reviews = [r for _, r in jsonl(work / REVIEWS)]
        said = comments_of(reviews, self.meta, read_json(work / INLINE))
        # A comment as a finding cites it (`raised_by`) and the card shows it: its
        # author and link, never its text, which rides in no block.
        self.comments = {
            k: {"login": c["login"], "url": c["url"]} for k, c in said.items()
        }
        # What the PR's author said where, by the name a Validation's `where` gives it:
        # the PR body, or a review or comment of the author's own by its id -- an
        # "author-reported" number is the author's, never another reviewer's or a bot's.
        # A deleted account is no one's (GHOST): no comment is shown to be a deleted
        # author's, whose body alone stays theirs.
        body = self.meta.get("body")
        author = (self.meta.get("author") or {}).get("login")
        self.said = {
            k: own_words(c["body"])
            for k, c in said.items()
            if text(author)
            and login_key(author) != login_key(GHOST)
            and login_key(c["login"]) == login_key(author)
        }
        self.said["PR body"] = own_words(body if isinstance(body, str) else "")
        self.jobs = jobs_at(read_json(work / CHECK_RUNS), self.trees["head"])
        # Whether triage requires runtime evidence (validation.txt says why): the one
        # fact that tells the Validation line's N/A from its NOT RUN.
        requirement = read_json(work / REQUIREMENT)
        self.required = (
            requirement.get("required") if isinstance(requirement, dict) else None
        )
        if type(self.required) is not bool:
            raise PanelError(f"{REQUIREMENT}: required is not true or false")
        lines = jsonl(work / PRIOR)
        for n, row in lines:
            problem = prior_problem(row)
            if problem:
                raise PanelError(
                    f"{PRIOR}: line {n}: no open finding a block carries: {problem}"
                )
        rows = [row for _, row in lines]
        distinct(rows, PRIOR)
        self.prior = {r["id"]: r for r in rows}
        self.seen = {}

    def site(self, path, side):
        """The line count of `path` in `side`'s tree, or None where it is no file. A
        string no path can be (a NUL, a lone surrogate no file name encodes) is no file
        either: this is where a finder's path first meets git, so it is decided here and
        never reaches a process argument. git listing no file there is None; git
        failing to answer is RunFactsError, never "no file"."""
        key = (path, side)
        if key not in self.seen:
            self.seen[key] = self.line_count(path, side)
        return self.seen[key]

    def line_count(self, path, side):
        """site's answer, asked of git: the lines of the file `side`'s tree lists at
        `path`, or None where it lists no file there. A symbolic link is a file with
        no lines: its text is a path, no source, so a finding there names no line. So is
        a submodule's gitlink (a `commit` entry): a pin bump's place is the path alone."""
        try:
            found = tree_entry(self.root, self.trees[side], path)
            if found is not None and found[1] == "commit":
                return 0
            if found is None or found[1] != "blob":
                return None
            if found[0] == SYMLINK:
                return 0
            blob = git(self.root, "cat-file", "blob", found[2])
        except (GitError, OSError) as exc:
            raise RunFactsError(
                f"git could not read {path} at the {side}: {exc}"
            ) from exc
        ends = blob.endswith(b"\n") or not blob
        return blob.count(b"\n") + (not ends)


def out_of_scope(finding, rnd):
    """Why a finding is outside the PR's files, or [] (none known: no file checked),
    every round alike: in scope at one of them, at the PR text, or, a K2, K3 or K8
    site outside them, where its `via` names one -- the one finding `via` is read on,
    refused on any other whether the files are known or not."""
    files, where, via = rnd.files, finding["file"], finding.get("via")
    inside = where in PR_TEXT or (files is not None and where in files)
    if via is not None and (inside or finding["class"] not in OUTSIDE):
        sites = ", ".join(OUTSIDE)
        return [f"`via` is read on a {sites} site outside the PR's files alone"]
    if files is None or inside or via in files:
        return []
    if finding["class"] in OUTSIDE:
        return [f"{where} is outside the PR's files, and its `via` names none of them"]
    return [f"{where} is outside the PR's files"]


def place_problem(where, side, line, rnd):
    """Why `where` (a path, or the PR text), `side` and `line` are no place the run
    holds, as a list: a file at that side's tree and a line of it (or null), or the PR
    text, the head's, with no line."""
    if not isinstance(side, str) or side not in SIDES:
        return ["side is not head or base"]
    if line is not None and type(line) is not int:
        return ["line is not a number or null"]
    if where in PR_TEXT:
        bad = ["the PR text has no line"] if line is not None else []
        return bad + (["the PR text is the head's"] if side != "head" else [])
    if rnd.site(where, side) is None:
        return [f"{where} is not a file at the {side}"]
    if line is not None and not 1 <= line <= rnd.site(where, side):
        return [f"line {line} is not a line of {where} at the {side}"]
    return []


def raised_problem(raised_by, rnd):
    """Why a finding's `raised_by` is no list of the comments it restates, as a list:
    distinct ids of reviews or comments on the PR (comments.txt `id=...`) -- a finding
    may restate several, and cites each; none (an empty list, or no key) when it
    restates none."""
    if raised_by is None:
        return []
    if not (isinstance(raised_by, list) and all(map(text, raised_by))):
        return ["raised_by is not a list of comment ids"]
    if len(set(raised_by)) != len(raised_by):
        return ["raised_by names a comment twice"]
    return [
        f"raised_by {r!r} is the id of no review or comment on the PR"
        for r in raised_by
        if r not in rnd.comments
    ]


def problems(finding, rnd):
    """What is wrong with one finding object, as sentences: first a key it lacks or
    holds beyond its fields (keys_problem), then each value."""
    keys = keys_problem(finding, REQUIRED, (*FIELDS, REFUTATION))
    if keys:
        return [keys]
    bad = [
        f"{k} is not one line of text"
        for k in (*TEXT, REFUTATION)
        if not text(finding.get(k))
    ]
    bad += [
        f"{k} is not one line of text"
        for k in OPTIONAL_TEXT
        if finding.get(k) is not None and not text(finding[k])
    ]
    if bad:
        return bad
    where, line, sev = finding["file"], finding.get("line"), finding["sev"]
    side = finding.get("side")
    if sev not in SEVERITY:
        bad.append(f"sev {sev!r} is not one of {', '.join(SEVERITY)}")
    basis = finding.get("basis")
    if basis not in BASES:
        bad.append(f"basis {basis!r} is not one of {', '.join(BASES)}")
    elif basis == "inferred" and sev in IMPORTANT:
        bad.append(INFERRED_IS_NO_IMPORTANT)
    if finding["class"] not in rnd.rules:
        bad.append(f"class {finding['class']!r} is not a rule derived for this PR")
    if side == "base" and finding["class"] != BASE_SIDE:
        bad.append(f"only a {BASE_SIDE} caller is on the base tip")
    else:
        bad += place_problem(where, side, line, rnd)
    bad += raised_problem(finding.get("raised_by"), rnd)
    return bad or out_of_scope(finding, rnd)


def ruled(ledger, cls):
    """The ledger's verdict on `cls`, or None."""
    entry = ledger.get(cls)
    return entry.get("verdict") if isinstance(entry, dict) else None


def card_problem(card, rnd):
    """Why card.json is unusable, or ''."""
    if not isinstance(card, dict) or not text(card.get("what")):
        return f"{CARD} needs `what`, one line"
    why = keys_problem(card, ("what", "validation"))
    if why:
        return f"{CARD} {why}"
    why = validation_problem(card.get("validation"), rnd)
    return f"{CARD} `validation`: {why}" if why else ""


# The Validation line's states with no evidence (SKILL.md Step 7.6a): N/A, nothing to
# validate; NOT RUN, evidence the PR needs and nobody ran.
NO_EVIDENCE = ("N/A", "NOT RUN")
# The commit an author names: a git object name, in either case, or `unstated` when
# they name none.
SHA = re.compile(r"[0-9a-fA-F]{7,40}")
# The parts of a card's `validation`, each with exactly its fields, every one a line but
# a run's `jobs`: the CI jobs it read, by GitHub's check run id (ci/check_runs.json).
VALIDATION_PARTS = {
    "run": ("jobs",),
    "author": ("sha", "numbers", "where"),
    "none": ("kind", "why"),
}


def validation_problem(v, rnd):
    """Why a card's `validation` is no Validation line, or ''. It is {"run": {"jobs"},
    "author": [{"sha", "numbers", "where"}, ...]} with one or both -- the CI jobs read
    at this head, each by its check run id (what each showed is its conclusion, the
    run's fact, never a finder's words), and each report of the author's, the numbers
    at the commit they name (author_problem) -- or {"none": {"kind": "N/A" | "NOT
    RUN", "why"}}: N/A only where
    triage requires no runtime evidence, NOT RUN only where it does. Every reference is
    to a fact the run holds: a job at this head that ran (rnd.jobs), a commit git has.
    """
    if not isinstance(v, dict) or not v:
        return 'not an object of "run" and "author", or "none"'
    keys = keys_problem(v, (), ("none",) if "none" in v else ("run", "author"))
    if keys:
        return keys + ' ("none" stands alone; else "run", "author" or both)'
    for part, fields in VALIDATION_PARTS.items():
        if part not in v:
            continue
        # The author may report several runs (the PR body, a comment at the head):
        # each is one report, cited where it was said.
        if part == "author" and not (isinstance(v[part], list) and v[part]):
            return '"author" is not a list of the author\'s reports, one or more'
        for item in v[part] if part == "author" else [v[part]]:
            if not isinstance(item, dict):
                return f'"{part}" is not an object'
            keys = keys_problem(item, fields)
            if keys:
                return f'"{part}" {keys}'
            bad = [k for k in fields if k != "jobs" and not text(item[k])]
            if bad:
                return f'"{part}" {bad[0]} is not one line'
    if "run" in v:
        jobs = v["run"]["jobs"]
        if not (isinstance(jobs, list) and jobs and all(type(j) is int for j in jobs)):
            return '"run" jobs is not a list of check run ids (ci/check_runs.json)'
        if len(set(jobs)) != len(jobs):
            return '"run" jobs names a job twice'
        for j in jobs:
            if j not in rnd.jobs:
                return f'"run" job {j} is no job that finished at this head'
            if rnd.jobs[j]["conclusion"] not in RESULTS:
                return (
                    f'"run" job {j} concluded {rnd.jobs[j]["conclusion"]!r}: no result '
                    f"(evidence is a job that concluded {', '.join(RESULTS)})"
                )
    if "none" in v:
        kind = v["none"]["kind"]
        if kind not in NO_EVIDENCE:
            return f'"none" kind {kind!r} is not {" or ".join(NO_EVIDENCE)}'
        if (kind == "N/A") == rnd.required:
            return (
                f"{kind}, but triage says runtime evidence is "
                f"{'required' if rnd.required else 'not required'} (validation.txt)"
            )
    for a in v.get("author", ()):
        why = author_problem(a, rnd)
        if why:
            return why
    return ""


def author_problem(a, rnd):
    """Why one report of the author's is not cited where they said it, or '': the PR
    body or a review or comment of the PR's author (Round.said), whole lines of it,
    quoted, and the commit as the source names it, or `unstated` where it names none."""
    if a["sha"] != "unstated" and not SHA.fullmatch(a["sha"]):
        return f'author\'s "sha" {a["sha"]!r} is no commit name nor "unstated"'
    said = rnd.said.get(a["where"])
    if said is None:
        return (
            f'author\'s "where" {a["where"]!r} is neither "PR body" nor the id of a '
            "review or comment of the PR's author (comments.txt `id=...`)"
        )
    named = re.search(rf"(?<![0-9a-f]){a['sha']}(?![0-9a-f])", said, re.IGNORECASE)
    if a["sha"] != "unstated" and not named:
        return (
            f'author\'s "sha" {a["sha"]!r} is not a commit {a["where"]} names: give the '
            'commit as the author wrote it there, or "unstated"'
        )
    if quote_span(one_spaced(a["numbers"]), said) is None:
        return (
            f"author's \"numbers\" is not the author's words: quote whole lines of "
            f"{a['where']} as it says them, one line or more (any run of spaces or "
            "line breaks as one space)"
        )
    return ""


def own_words(text):
    """`text` with every line it quotes from another put out of reach: a markdown quote
    (a `>` line, in a list item or indented too, and the lines that continue it up to a
    blank line) and an HTML `<blockquote>`, never a line of a fenced code block (the
    author's own output). A quoted line becomes QUOTED, which no quote matches and no
    quote spans (quote_span): the words of the one who wrote it, never another's."""
    out, fence, quoting, html = [], False, False, False
    for line in text.splitlines():
        bare = line.strip()
        if bare.startswith(("```", "~~~")):
            fence, quoting = not fence, False
        elif not fence:
            html = html or "<blockquote" in bare.lower()
            quoting = bool(bare) and (quoting or bool(QUOTE_MARK.match(line)))
            if html or quoting:
                html = html and "</blockquote" not in bare.lower()
                out.append(QUOTED)
                continue
        out.append(line)
    return "\n".join(out)


# A markdown quote line: `>` after any indent or list marker.
QUOTE_MARK = re.compile(r"\s*(?:[-*+]\s+|\d+[.)]\s+)*>")
# What a quoted line becomes in the author's words: a line no quote holds.
QUOTED = "\x00"


def one_spaced(words):
    """`words` with every run of whitespace one space: a quote of a body over several
    lines is one line of the same words."""
    return " ".join(words.split())


def said_lines(source):
    """`source`'s non-blank lines, each one_spaced: the lines a quote is held to."""
    return [one_spaced(x) for x in source.splitlines() if x.strip()]


def quote_span(quote, source):
    """(first, end) of the run of `source`'s non-blank lines that `quote` is, each line
    and the quote one_spaced, or None: a quote is whole lines of what the author said,
    never a word or a half-line cut out of them, and its lines are where it is (quotes
    of overlapping lines are one fact, validation_line; of other lines, two)."""
    lines = said_lines(source)
    # The lines joined as a quote joins them, with where each line starts and ends.
    starts, ends, at = {}, {}, 0
    for n, line in enumerate(lines):
        starts[at], ends[at + len(line)] = n, n + 1
        at += len(line) + 1
    joined = " ".join(lines)
    found = joined.find(quote) if quote else -1
    while found != -1:
        end = found + len(quote)
        if found in starts and end in ends:
            return starts[found], ends[end]
        found = joined.find(quote, found + 1)
    return None


# The conclusions of a job that ran to a result: what a run read is evidence of.
RESULTS = ("success", "failure", "timed_out")


def commit_status(rnd, sha):
    """(the commit's name as git gives it, what it is to this PR), for the commit the
    PR's author names: a commit of this PR (on the head's history, not the base's), one
    of the base, one off the head's history (an earlier revision, another branch), or
    none the run holds -- a fact the card states, never a reason to refuse the claim."""
    if sha == "unstated":
        return sha, ""
    full = resolve_commit(rnd.root, sha)
    if full is None:
        # As git would name it, in its case: one commit however the author cased it.
        return sha.lower(), "a commit the run does not hold"
    # The base first: its tip need not be merged into the head, and is still the base.
    if is_ancestor(rnd.root, full, rnd.trees["base"]):
        return full[:12], "a commit of the base, not of this PR"
    if not is_ancestor(rnd.root, full, rnd.trees["head"]):
        return (
            full[:12],
            "not on the head's history: an earlier revision or another branch",
        )
    return full[:12], "a commit of this PR"


def validation_facts(v, rnd):
    """{fact: its card text} of a checked `validation`, one entry a fact it states. The
    facts are cited, never retyped: each CI job it read (by id; name linked and
    conclusion as the run holds it, Round.jobs) and the author's report (the commit as
    git resolves it and what it is to this PR, the author's own words where they said
    them: validation_problem holds the quote to its source, and the fact is the lines
    it quotes). A state with no evidence carries the finder's own reason, a judgment,
    shown as each finder words it."""
    facts = {}
    for j in v.get("run", {}).get("jobs", ()):
        job = rnd.jobs[j]
        facts[("job", j)] = f"{link(job['name'], job['url'])}: {job['conclusion']}"
    for a in v.get("author", ()):
        name, what = commit_status(rnd, a["sha"])
        span = quote_span(one_spaced(a["numbers"]), rnd.said[a["where"]])
        fact = ("author", name, what, a["where"], span)
        facts[fact] = author_report(fact, rnd)
    if "none" in v:
        kind, why = v["none"]["kind"], v["none"]["why"]
        facts[("none", kind, why)] = f"{kind} — {code(why)}"
    return facts


def author_report(fact, rnd):
    """The card's text of an author's report (validation_facts): the commit the finders
    cited -- "no commit cited", never "not stated": a source may name one a finder left
    uncited -- and the start of the lines it is, the rest where the author said it."""
    _, name, what, where, (first, end) = fact
    at = f"at {code(name)} ({what})" if what else "no commit cited"
    words = " ".join(said_lines(rnd.said[where])[first:end])
    return f"author-reported, {at} — {code(short(words, QUOTE_SHOWN))}, " + said_where(
        where, rnd
    )


def merged_reports(said, rnd):
    """`said` ({fact: (text, [finder])}, validation_line) with the author's reports of
    one commit at one place whose lines overlap made one, over the lines of them all,
    stated by every finder who quoted any of them: two finders quoting overlapping
    lines of one report state one fact, not two."""
    out = {}
    for fact, (text, names) in said.items():
        hits = [f for f in out if fact[0] == "author" and overlap(f, fact)]
        if not hits:
            out[fact] = (text, names)
            continue
        spans = [fact[4], *(f[4] for f in hits)]
        merged = (*fact[:4], (min(s[0] for s in spans), max(s[1] for s in spans)))
        every = [n for f in hits for n in out[f][1]] + names
        # The merged report stands where the first of them stood.
        out = {(merged if f == hits[0] else f): v for f, v in out.items()}
        out = {f: v for f, v in out.items() if f not in hits[1:]}
        out[merged] = (author_report(merged, rnd), list(dict.fromkeys(every)))
    return out


def overlap(a, b):
    """Whether two author's-report facts (validation_facts) are of one commit at one
    place and their lines overlap."""
    return a[:4] == b[:4] and a[4][0] < b[4][1] and b[4][0] < a[4][1]


def said_where(where, rnd):
    """Where the author said their numbers, as the card names it: the PR body, or the
    review or comment by its author, linked (link)."""
    if where == "PR body":
        return "in the PR body"
    ref = rnd.comments[where]
    return f"in {link(ref['login'], ref['url'])}'s review or comment"


def link(label, url):
    """`label` as a markdown link to `url` when the url is GitHub's (a comment's or a
    job's, as the run fetched it), else the label alone: the label is a code span, so
    nothing in it is markup, and a same-PR link notifies nobody."""
    shown = code(label)
    return (
        f"[{shown}]({url})"
        if isinstance(url, str) and GITHUB_URL.fullmatch(url)
        else shown
    )


# A link the card renders: an https GitHub URL with nothing in it that ends the link.
GITHUB_URL = re.compile(r"https://github\.com/[A-Za-z0-9._~/#?=&%-]+")


def validation_line(finders, rnd):
    """The card's Validation line from every finder's checked `validation` ([(name,
    validation)]): each fact any of them states, once (validation_facts), every model
    text a code span -- the CI jobs read at this head, those that did not pass first,
    then the author's reports, each kind in the order the finders cite them (a fact
    where any finder cites it soonest among its kind, as no finder outranks another,
    the first finder's order between two alike), and the states
    with no evidence -- and after a fact not every finder states, the names of those
    that do. One line however the finders differ: a fact no finder states twice, and
    past SHOWN (by kind) of the facts every finder states, the rest of those counted: a
    fact not every finder states is a difference between them, never counted away."""
    said, soonest = {}, {}
    for name, v in finders:
        # A fact's place among its own kind: no kind's count moves another's.
        at = collections.Counter()
        for fact, shown in validation_facts(v, rnd).items():
            names = said.setdefault(fact, (shown, []))[1]
            if name not in names:
                names.append(name)
            soonest[fact] = min(soonest.get(fact, at[fact[0]]), at[fact[0]])
            at[fact[0]] += 1
    said = merged_reports({f: said[f] for f in sorted(said, key=soonest.get)}, rnd)

    def shown(facts, kind):
        agreed = [f for f in facts if len(said[f][1]) == len(finders)]
        counted = agreed[SHOWN[kind] :]
        out = [said[f][0] + by(said[f][1]) for f in facts if f not in counted]
        return out + ([f"{len(counted)} more {kind}"] if counted else [])

    def by(names):
        return f" ({', '.join(names)})" if len(names) < len(finders) else ""

    # In the order the finders cite them, the evidence that exercises the change first.
    jobs = [f for f in said if f[0] == "job"]
    passed = [f for f in jobs if rnd.jobs[f[1]]["conclusion"] == "success"]
    parts = []
    if jobs:
        failed = [f for f in jobs if f not in passed]
        read = shown(failed, "that did not pass") + shown(passed, "that passed")
        parts.append(f"CI read at this head — {', '.join(read)}")
    reports = [f for f in said if f[0] == "author"]
    parts += shown(reports, "author's report(s) every finder quotes")
    parts += [s + by(names) for f, (s, names) in said.items() if f[0] == "none"]
    return "; ".join(parts)


def entries(steps, key, names, shape, optional=None):
    """Problems of one section of steps.json: an object holding exactly `names`, each
    value of `shape` -- a text, or an object of its enum fields, a `why`, the keys
    `optional(value)` allows, and nothing else."""
    section = steps.get(key)
    if not isinstance(section, dict):
        return [f"{key} is not an object"]
    bad = [f"{key} lacks {n}" for n in names if n not in section]
    bad += [
        f"{key} holds {n!r}, which it was not asked for"
        for n in section
        if n not in names
    ]
    for name in names:
        if name not in section:
            continue
        value = section[name]
        if shape is None:
            if not text(value):
                bad.append(f"{key}[{name!r}] is not one line")
            continue
        if not isinstance(value, dict):
            bad.append(f"{key}[{name!r}] is not an object")
            continue
        why = [k for k, allowed in shape.items() if value.get(k) not in allowed]
        if why:
            bad.append(f"{key}[{name!r}] {why[0]} is not one of {shape[why[0]]}")
            continue
        if not text(value.get("why")):
            bad.append(f"{key}[{name!r}] why is not one line")
            continue
        extra = optional(value) if optional else ()
        keys = keys_problem(value, ("why", *shape), extra)
        if keys:
            bad.append(f"{key}[{name!r}] {keys}")
    return bad


def step_problems(steps, rnd):
    """What steps.json leaves undone: a prior open finding without its disposition, an
    answer, a check, a backbone file or a derived rule without its entry. A backbone
    file's tier is triage.py's alone (rules.json `tiers`); its entry holds what the
    finder found, not the tier again. It holds exactly the sections and entries the
    skeleton wrote, each entry its own keys: only a FILED verdict names a `finding`."""
    if not isinstance(steps, dict):
        return [f"{STEPS} is not an object"]
    sections = keys_problem(steps, STEP_SECTIONS)
    bad = [f"{STEPS} {sections}"] if sections else []
    bad += entries(steps, "priors", list(rnd.prior), {"disposition": DISPOSITIONS})
    bad += entries(steps, "answers", ANSWERS, None)
    bad += entries(steps, "diagnostic", CHECKS, None)
    bad += entries(steps, "core_files", rnd.backbone, {"status": STATUSES})
    return bad + entries(
        steps,
        "ledger",
        rnd.rules,
        {"verdict": LEDGER},
        lambda v: ("finding",) if v["verdict"] == "FILED" else (),
    )


def read_finder(finder, work, rnd):
    """(card, steps, [(line number, finding)], [rejection]) of one finder, each of its
    files read once; PanelError drops it. A rejection is {"line", "why": [sentences]}
    for a finding line, {"rule", "why"} for a ledger FIRE with no accepted finding, a
    FILED naming none, or a rule left UNCHECKED; nothing else of a rejected line is read.
    Each is the finder's to finish (`check` names them): union takes no finder with one.
    A finder directory holds those three files and nothing else (a helper belongs under
    TMPDIR)."""
    extra = sorted(p.name for p in finder.iterdir() if p.name not in FINDER_FILES)
    if extra:
        raise PanelError(f"holds {extra!r}: a finder writes only {list(FINDER_FILES)}")
    card, steps = read_json(finder / CARD), read_json(finder / STEPS)
    why = card_problem(card, rnd)
    if why:
        raise PanelError(why)
    bad = step_problems(steps, rnd)
    if bad:
        raise PanelError(f"{STEPS}: {'; '.join(bad[:3])}" + (" ..." if bad[3:] else ""))
    ledger = steps["ledger"]
    kept, rejected = [], []
    for n, row in jsonl(finder / FINDINGS):
        bad = ["not a JSON object"] if row is None else problems(row, rnd)
        if not bad and ruled(ledger, row["class"]) != "FIRE":
            bad = [f"class {row['class']} is not FIRE in the ledger"]
        if bad:
            rejected.append({"line": n, "why": bad})
        else:
            kept.append((n, {k: row[k] for k in FIELDS if k in row}))
    classes, lines = {f["class"] for _, f in kept}, {n for n, _ in kept}
    rejected += [
        {"rule": r, "why": [f"ledger FIRE {r}, no accepted finding"]}
        for r in rnd.rules
        if ruled(ledger, r) == "FIRE" and r not in classes
    ]
    for r in rnd.rules:
        n = ledger[r].get("finding") if ruled(ledger, r) == "FILED" else None
        if ruled(ledger, r) == "FILED" and (type(n) is not int or n not in lines):
            why = f"ledger FILED {r}: finding {n!r} is no accepted line of {FINDINGS}"
            rejected.append({"rule": r, "why": [why]})
    rejected += [
        {"rule": r, "why": [f"ledger UNCHECKED {r}: finish the check, then rule it"]}
        for r in rnd.rules
        if ruled(ledger, r) == "UNCHECKED"
    ]
    return card, steps, kept, rejected


def finding_line(finding):
    """One card line, the place and every model field a code span each; the id goes
    last."""
    anchor = shown_anchor(finding)
    out = f"{SEVERITY[finding['sev']]} {anchor} {code(finding['problem'])}"
    out += f" {code(finding['action'])}"
    out += raised(finding) + f" [{code(finding['id'])}]"
    return out + wrong_line(finding) + folded_lines(finding)


def wrong_line(finding):
    """Under a finding the readers keep, each part of its account any of them marks
    wrong and how many of those keeping it do (`wrong_counts`), in the panel's
    words (WRONG): its defect holds, and the author checks the detail at the code
    before acting on it."""
    parts = marked_parts(finding.get("wrong_counts"))
    if not parts:
        return ""
    if finding.get("doubted"):
        return (
            f"\n  ↳ the readers: {parts} -- shown as a Nit (every reader keeping it "
            "doubts its account); check it at the code first"
        )
    return f"\n  ↳ the readers: {parts} -- check it at the code first"


def marked_parts(counts):
    """`wrong_counts` in the panel's words (WRONG), each part with how many of the
    readers keeping the finding mark it, or "" where none does."""
    return "; ".join(
        f"{WRONG[p]} ({k} of {n})" for p, (k, n) in (counts or {}).items() if p in WRONG
    )


def shown_anchor(finding):
    """A finding's place as its card line shows it, new or still open alike: `file:line`
    a code span, then the base tip where it is there and "to check" where it is
    inferred (its `basis`), each as its fields, or its block, hold them."""
    anchor = code(anchor_of(finding))
    if finding.get("side") == "base":
        anchor += " (base tip)"
    if finding.get("basis") == "inferred":
        anchor += " (inferred: to check)"
    return anchor


def raised(finding):
    """` (also raised by <login>, ...)` for the comments already on the PR the finding,
    or one folded into it, restates (`raised`, made by annotate; a carried one as its
    block holds it, each shown only where it is text): each login a code span linked to
    its comment (link), so it is never an @-mention that notifies anyone."""
    refs = finding.get("raised")
    said = [
        link(r["login"], r.get("url"))
        for r in (refs if isinstance(refs, list) else ())
        if isinstance(r, dict) and text(r.get("login"))
    ]
    return f" (also raised by {', '.join(said)})" if said else ""


def anchor_of(finding):
    """`file:line` of a finding, or its file when it names no line; a carried one's
    fields are as an earlier block holds them, so each is read as its type allows."""
    where, line = str(finding.get("file")), finding.get("line")
    return f"{where}:{line}" if type(line) is int and line else where


def folded_lines(finding):
    """Under a finding, each finding folded into it (a duplicate of it, or a repeat of
    an open one) by its id: the readers judged it the same defect, so all it can add is
    another place, named when it differs from this finding's, with how many of its
    readers mark it off where any do (wrong_line)."""
    here = anchor_of(finding)
    lines = []
    for f in finding.get("folded", ()):
        line = f"\n  ↳ also {code(f['id'])}"
        if anchor_of(f) != here:
            line += f" at {code(anchor_of(f))}"
            doubt = marked_parts(f.get("wrong_counts"))
            line += f" (the readers: {doubt})" if doubt else ""
        lines.append(line)
    return "".join(lines)


def annotate(finding, folds, comments):
    """`finding` as the card shows it and the hidden block carries it: with the
    findings folded into it (`folds`: id and place each) and `raised` -- every comment
    already on the PR it or a fold restates, by `raised_by` id, its author and link as
    the run holds them (`comments`), with each open finding's own, its or a fold's, as
    its block carried them. The one place a finding's company on the card is decided: finding_line, still_line
    and carried_fields read only this. An open finding's fields are as its block holds
    them, each read as its type allows (a `raised` that is no list carries nothing)."""
    refs = []
    for f in (finding, *folds):
        carried = f.get("raised")
        cited = [comments.get(c) for c in f.get("raised_by") or ()]
        for ref in [*(carried if isinstance(carried, list) else ()), *cited]:
            if isinstance(ref, dict) and ref not in refs:
                refs.append(ref)
    out = {k: v for k, v in finding.items() if k != "raised_by"}
    # A fold's place is another place of the defect, with how many of its readers mark
    # it off where any do.
    out["folded"] = [
        {
            "id": f.get("id"),
            "file": f.get("file"),
            "line": f.get("line"),
            "wrong_counts": {
                k: v for k, v in (f.get("wrong_counts") or {}).items() if k == "place"
            },
        }
        for f in folds
    ]
    out["raised"] = refs
    return out


def review_line(posted, still, asks_split, process=frozenset()):
    """(verdict code, the card's Review line) from what is posted and still open from
    an earlier round, the count of both by severity (the Panel line says how many are
    still open), a pre-existing one counted apart -- the card shows it, and it is not
    this PR's to fix: a verdict the PR's author can act on, every one. Whatever the
    review itself left undone -- a finder's line union could not take, a check not
    finished, a finding no majority decided -- stops union or the gate before any card.
    Nothing found where the review asks for a split (`asks_split`: Round.asks_split)
    is no LGTM but a word to split, the one thing the author can do."""
    every = posted + still
    # A before-merge item (`process`: the project's process rules) is counted apart: it
    # is no defect of the code; the card lists it under the findings, not among them.
    items = [f for f in every if is_process(f, process)]
    rows = [f for f in every if not is_process(f, process)]
    imp = sum(1 for f in rows if f.get("sev") in IMPORTANT)
    nit = sum(1 for f in rows if f.get("sev") == "nit")
    pre = sum(1 for f in rows if f.get("sev") == "pre-existing")
    count = f"{imp} Important, {nit} Nit"
    count += f", {len(items)} before merge" if items else ""
    apart = f"; {pre} pre-existing, not this PR's" if pre else ""
    if any(f.get("sev") == "red" for f in every):
        verdict, line = "block", f"🔴 BLOCK — {count}{apart}"
    elif imp or nit or any(f.get("sev") in IMPORTANT for f in items):
        verdict, line = "needs_work", f"⚠️ NEEDS WORK — {count}{apart}"
    elif asks_split:
        verdict = "split"
        line = (
            f"✂️ SPLIT — {count} in the part read{apart}; the diff is beyond one "
            "review pass, so split it for a whole review"
        )
    else:
        verdict = "lgtm"
        line = f"✅ LGTM — {count}{apart or ', nothing to fix'}"
    return verdict, f"Review: {line}"


def is_process(finding, process):
    """Whether a finding is a before-merge item: of a process rule (rules.json
    `process`), at an Important severity or a Nit -- a pre-existing one is never the
    PR's to do."""
    return finding.get("class") in process and finding.get("sev") != "pre-existing"


def before_merge_line(item):
    """One line of the before-merge list: its place and its Action, cut to
    BEFORE_MERGE_ACTION characters, a 🔴 one marked so; its id last."""
    mark = "🔴 " if item.get("sev") == "red" else ""
    action = code(short(str(item.get("action")), BEFORE_MERGE_ACTION))
    return f"- {mark}{shown_anchor(item)} {action} [{code(str(item.get('id')))}]"


def coverage(rnd):
    """The Coverage line from rules.json, which triage.py writes, or None; with the
    advice to split in the round that asks for it (Round.asks_split) alone, so the line
    and the verdict say the same thing every round."""
    words = rnd.facts.get("coverage")
    if not words:
        return None
    return f"Coverage: {words}" + (f" {SPLIT_ADVICE}" if rnd.asks_split else "")


# What the first review of a diff beyond one pass says beside its findings.
SPLIT_ADVICE = (
    "Findings below are a sample, not a sweep: re-reviews of a diff this size return a "
    "similar count each time without converging. Recommend splitting along the seams "
    "the diff already has -- a reader cannot tell a complete review from a partial one "
    "by reading it. The findings below are to fix either way; the split is advice."
)


def validation_of(cards, panel, rnd):
    """The card's Validation line, of every finder's `validation` (validation_line)."""
    finders = [(n, c["validation"]) for n, c in zip(panel["finders"], cards)]
    return f"Validation: {validation_line(finders, rnd)}"


def verdict_of(rnd, finders, findings, priors, notes, carry):
    """The verdict as data: everything the card and the posted review show. `finders`
    is (every finder's card, panel.json); `priors` (still open, closed) of the last
    round's open findings."""
    cards, panel = finders
    still, closed = priors
    verdict, review = review_line(findings, still, rnd.asks_split, rnd.process)
    items = [(f, finding_line(f)) for f in findings if is_process(f, rnd.process)]
    items += [(f, still_line(f)) for f in still if is_process(f, rnd.process)]
    findings = [f for f in findings if not is_process(f, rnd.process)]
    still = [f for f in still if not is_process(f, rnd.process)]
    return {
        "pr": rnd.meta.get("number"),
        "head": rnd.meta.get("headRefOid"),
        "verdict": verdict,
        "review": review,
        # One sentence of what the PR does: the first finder's words (SKILL.md 7.6a).
        "what": code(cards[0]["what"]),
        "coverage": coverage(rnd),
        "scope": rnd.kept.get("line"),
        "validation": validation_of(cards, panel, rnd),
        "notes": list(notes),
        "findings": [dict(f, text=finding_line(f)) for f in findings],
        "still_open": [still_line(f) for f in still],
        # The before-merge items, this round's and those still open alike, each one line
        # (before_merge_line) and in full (finding_line or still_line).
        "before_merge": [
            {"id": f.get("id"), "line": before_merge_line(f), "text": full}
            for f, full in items
        ],
        "closed": [still_line(f) for f in closed],
        "carry": carry,
    }


def carry_line(data):
    """The hidden block. json.dumps emits `<` and `>` only inside strings, where they
    are written \\u003c and \\u003e, so neither marker can occur in its JSON."""
    out = json.dumps(data, ensure_ascii=True, separators=(",", ":"))
    return CARRY + out.replace("<", "\\u003c").replace(">", "\\u003e") + CARRY_END


def carried(body):
    """The hidden block a review body ends with, as data, or None: the text after its
    last marker, which must close it, read with json.loads."""
    _, mark, rest = (body or "").rstrip().rpartition(CARRY)
    if not mark or not rest.endswith(CARRY_END):
        return None
    try:
        data = json.loads(rest[: -len(CARRY_END)])
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def still_line(prior):
    """One card line for a finding of an earlier round still open: its own words, its
    problem and its Action as that round's hidden block carried them, each a code span,
    for one that card did not show (a Nit its cap cut) that it was not shown, and under
    it this round's readers' marks and the findings folded into it."""
    anchor = shown_anchor(prior)
    if prior.get("shown") is False:
        anchor += " (not shown last round: over the cap of Nits)"
    sev = SEVERITY.get(prior.get("sev"), SEVERITY["warn"])
    problem = code(short(str(prior.get("problem")), CARRY_PROBLEM))
    action = code(short(str(prior.get("action")), CARRY_PROBLEM))
    out = f"{sev} {anchor} {problem} {action}{raised(prior)} [{code(str(prior['id']))}]"
    return out + wrong_line(prior) + folded_lines(prior)


STILL_OPEN = "**Still open from an earlier round:**"
BEFORE_MERGE = (
    "**Before merge** ({n}: evidence, tests and PR text the process asks for; each in "
    "full below):"
)
CLOSED = "**Closed this round:**"


def render_card(v):
    """card.md, from the verdict; its first line is the Review line with the count."""
    lines = [v["review"], "", f"**{v['what']}**", ""]
    lines += [x for x in (v["coverage"], v["scope"], v["validation"]) if x]
    lines += v["notes"]
    if v["findings"]:
        lines += [""] + [f["text"] for f in v["findings"]]
    if v.get("still_open"):
        lines += ["", STILL_OPEN] + v["still_open"]
    items = v.get("before_merge") or []
    if items:
        lines += ["", BEFORE_MERGE.format(n=len(items))]
        lines += [i["line"] for i in items[:MAX_BEFORE_MERGE]]
        if len(items) > MAX_BEFORE_MERGE:
            lines.append(f"- …and {len(items) - MAX_BEFORE_MERGE} more, below")
        lines += ["", "<details><summary>The before-merge items in full</summary>", ""]
        lines += [i["text"] for i in items] + ["", "</details>"]
    if v.get("closed"):
        lines += ["", CLOSED] + v["closed"]
    if v.get("carry"):
        lines += ["", carry_line(v["carry"])]
    return "\n".join(lines) + "\n"


def clear(work, names):
    """Delete `names` in `work`, in order (a directory whole): a stage's outputs and
    every later stage's. Every name is tried; the first failure is raised after."""
    failed = []
    for name in names:
        path = work / name
        try:
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
        except OSError as exc:
            failed.append(exc)
    if failed:
        raise failed[0]


def take_finder(work, finder, k, rnd):
    """(card, steps, rows, rejections) of finder k; PanelError drops it."""
    card, steps, kept, rejected = read_finder(finder, work, rnd)
    rows = []
    for n, f in kept:
        at = None if f["file"] in PR_TEXT else rnd.trees[f["side"]]
        fid = f"r{rnd.number}.{k}.{n}"
        rows.append(dict(f, id=fid, finder=finder.name, at=at))
    return card, steps, rows, rejected


def prior_item(prior):
    """An open finding of the last round as the vote takes it: its fields as that
    round's block carried them, at the place fetch.sh followed it to (`changed` where
    the code at its line changed since, prior_problem), marked `prior`."""
    keep = carried_fields(prior)
    sev = keep["sev"] if keep["sev"] in SEVERITY else "warn"
    item = dict(keep, sev=sev, prior=True)
    if prior.get("changed") is True:
        item["changed"] = True
    return item


def finder_dirs(names, work):
    """The run's directories of the finders `names`, in that order: one or more, each a
    FINDERS name once, and a directory of the run itself, never a link. A finder is
    named, never given as a path, so no other directory -- the head's tree, the merge
    target, one outside the run -- can stand for one. PanelError otherwise."""
    names = list(names)
    bad = [n for n in names if n not in FINDERS]
    if not names or bad:
        raise PanelError(f"finder {bad or names!r} is not one of {', '.join(FINDERS)}")
    if len(set(names)) != len(names):
        raise PanelError(f"a finder is named twice in {names!r}")
    dirs = [pathlib.Path(work) / n for n in names]
    gone = [d.name for d in dirs if d.is_symlink() or not d.is_dir()]
    if gone:
        raise PanelError(f"no finder directory {', '.join(gone)} in the run")
    return dirs


def seat_dir(work, name):
    """The directory `seat` made for the seat `name` in the run: under SEATS, holding
    the union and the list `seat` wrote into it. PanelError otherwise."""
    if not plain_name(name):
        raise PanelError(f"seat name {name!r} is not {NAME.pattern}")
    d = pathlib.Path(work) / SEATS / name
    for f in (d / UNION, d / ARTIFACTS):
        if d.is_symlink() or not f.is_file() or f.is_symlink():
            raise PanelError(f"no seat {name} in the run: `_panel.py seat` makes one")
    return d


def collect(work, dirs, rnd):
    """(union rows, panel.json, every finder's card) as `union` makes them from the
    finders' directories (`dirs`, finder_dirs of their names): the one computation
    `union` writes and `gate` checks what it reads against. PanelError naming every
    finder it drops and every line or rule it rejects: each is the finder's to finish
    (`check` names them first), and a card made around one would claim what nobody
    checked. RunFactsError, git failing on the run's clone, drops no finder: it is
    the run's."""
    dropped, rows, cards, filed = [], [], [], {}
    for k, finder in enumerate(dirs, 1):
        try:
            card, steps, found, bad = take_finder(work, finder, k, rnd)
        except RunFactsError:
            raise
        except PanelError as exc:
            dropped.append(f"finder {finder.name} dropped: {exc}")
            continue
        for b in bad:
            where = f"line {b['line']}" if "line" in b else f"rule {b['rule']}"
            dropped.append(f"finder {finder.name} {where}: {'; '.join(b['why'])}")
        cards.append(card)
        rows += found
        # Each FILED rule by the finding it is filed under (its id is that line's), so
        # the gate can say when that finding is killed and takes the rule's concern off.
        ids = {f["id"] for f in found}
        for r in rnd.rules:
            n = steps["ledger"][r].get("finding")
            fid = f"r{rnd.number}.{k}.{n}"
            if ruled(steps["ledger"], r) == "FILED" and fid in ids:
                filed.setdefault(fid, []).append(r)
    if dropped:
        raise PanelError("; ".join(dropped))
    rows += [prior_item(f) for f in rnd.prior.values()]
    distinct(rows, UNION)
    panel = {"finders": [d.name for d in dirs], "filed": filed}
    return rows, panel, cards


def present_finders(work):
    """The FINDERS whose directory the run holds: `union`'s finders when none is named."""
    return [n for n in FINDERS if (pathlib.Path(work) / n).is_dir()]


def union(work, finders=None):
    """Every finder's findings, with ids: union.jsonl, and panel.json, the finders (by
    name: every one the run holds, or those named); nothing when a finder is dropped
    or has a line or rule union rejects (collect)."""
    work = pathlib.Path(work)
    clear(work, UNION_OUT)
    try:
        names = present_finders(work) if finders is None else finders
        dirs, rnd = finder_dirs(names, work), Round(work)
        rows, panel, _ = collect(work, dirs, rnd)
    except PanelError as exc:
        print(f"PANEL NOT RUN: {exc}")
        return 1
    write_jsonl(work / UNION, rows)
    write_json(work / PANEL, panel)
    print(
        f"union: {len(rows) - len(rnd.prior)} finding(s) from {len(dirs)} "
        f"finder(s), and {len(rnd.prior)} open of the last round"
    )
    if not rows:
        print(f"union: {NOTHING_TO_VOTE}")
    return 0


# A union with no finding and none open of the last round: no reader is needed, and
# seat takes none (SKILL.md Step 7.7).
NOTHING_TO_VOTE = "no finding and none open of the last round -- run the gate, no seat"


def facts_not_read(work, exc):
    """check's answer where the run's facts, not the finder's files, cannot be read."""
    print(f"CHECK NOT RUN: the run's facts in {work} (not this finder's): {exc}")
    return 1


def check(work, name):
    """A finder's own self-check before it stops: what `union <work>` would say of the
    finder `name` (a FINDERS name), through the code union runs; writes nothing. 0 when
    union would take it with nothing rejected. The run's facts are read apart from the
    finder's files: facts union cannot read are the run's to fix, not the finder's, and
    are said so."""
    work = pathlib.Path(work)
    try:
        rnd = Round(work)
    except PanelError as exc:
        return facts_not_read(work, exc)
    try:
        (finder,) = finder_dirs([name], work)
        _, _, _, rejected = take_finder(work, finder, 1, rnd)
    except RunFactsError as exc:
        return facts_not_read(work, exc)
    except PanelError as exc:
        print(f"CHECK FAILED: finder {name} dropped: {exc}")
        return 1
    for bad in rejected:
        where = f"line {bad['line']}" if "line" in bad else f"rule {bad['rule']}"
        print(f"finder {name}: {where} rejected: {'; '.join(bad['why'])}")
    print(f"check: finder {name}: {len(rejected)} rejected")
    return 1 if rejected else 0


def check_ballot(work, name):
    """A reader's own self-check before it stops: what the gate would make of the
    ballot in the seat `name`, through the code the gate runs. 0 when the ballot votes
    on every finding of the seat's union, each row a vote. A ballot is checked before
    the gate, so it deletes the gate's outputs first, as seat does: a ballot written
    after a card never leaves that card to post. Beside that deletion it writes
    nothing."""
    d = seat_dir(work, name)
    clear(pathlib.Path(work), GATE_OUT)
    ids = {r["id"]: r for _, r in jsonl(d / UNION) if isinstance(r, dict) and "id" in r}
    # The rules a ballot's `class` may name: rules.json's, as the gate reads them.
    rules = read_json(pathlib.Path(work) / RULES).get("rules")
    only = vote_on(work, name, ids)
    votes, void = ballot(d / BALLOT, ids, rules if isinstance(rules, list) else None, only)
    if ids and not votes and not void:
        n = len(ids if only is None else only)
        void = [f"{name}: no {BALLOT} voting on {n} finding(s)"]
    for line in void:
        print(f"ballot {line}")
    print(f"check-ballot: seat {name}: {len(void)} problem(s)")
    return 1 if void else 0


def seat_facts(work):
    """What a verifier reads besides union.jsonl: every file fetch.sh lists as written
    (ARTIFACTS, the one list of the run's facts; no finder's file is on it) -- the facts
    every finding cites. A fact fetch adds is in every seat without a second list here
    to keep in step."""
    names = read_bytes(work / ARTIFACTS).decode("utf-8").split()
    facts = []
    for name in names[1:] if names[:1] == ["artifacts:"] else names:
        p = pathlib.PurePosixPath(name)
        if p.is_absolute() or ".." in p.parts:
            raise PanelError(f"{ARTIFACTS} names {name!r}, no path in the run")
        facts.append(p)
    return facts


def left_undecided(work):
    """The ids the last gate left undecided (NO MAJORITY), as its panel_tally.json says,
    or None: no tally, none undecided, or a tally of other seats than the run holds now
    (a seat made or a ballot checked since deletes it, so one left is that gate's)."""
    if not (work / TALLY).is_file():
        return None
    tally = read_json(work / TALLY)
    try:
        if tally["seats"] != seats(work):
            return None
        split = [r["id"] for r in tally["decided"] if r["outcome"] == "undecided"]
    except (KeyError, TypeError) as exc:
        raise PanelError(f"{TALLY} is not what the gate writes: {exc}") from exc
    return split or None


def vote_on(work, name, ids):
    """The ids the seat `name` votes on: those its VOTE_ON lists, or None for a seat
    without one, which votes on every finding. PanelError where it is not a non-empty
    list of distinct ids of the union."""
    f = pathlib.Path(work) / SEATS / name / VOTE_ON
    if not os.path.lexists(f):
        return None
    listed = read_json(f)
    if (
        not isinstance(listed, list)
        or not listed
        or not all(isinstance(i, str) and i in ids for i in listed)
        or len(set(listed)) != len(listed)
    ):
        raise PanelError(
            f"{SEATS}/{name}/{VOTE_ON} is not a list of findings of {UNION}"
        )
    return set(listed)


def seat(work, name):
    """A verifier's own directory under WORK/seats, with only what it reads, and its own
    ARTIFACTS naming exactly the facts copied into it. It is made whole beside the
    seats and renamed into place, so a seat cut short is never one the gate counts. A
    seat comes before the gate: it deletes the gate's outputs first, as union deletes
    every later stage's, so no card decided without this seat is left to post. A
    union with no finding and none open has nothing to vote on, and takes no seat."""
    work = pathlib.Path(work)
    split = left_undecided(work)
    clear(work, GATE_OUT)
    if not plain_name(name):
        raise PanelError(f"seat name {name!r} is not {NAME.pattern}")
    if not jsonl(work / UNION):
        raise PanelError(NOTHING_TO_VOTE)
    d = work / SEATS / name
    if os.path.lexists(d):
        raise PanelError(f"{d} exists: a seat is made once")
    part = work / f".{SEATS}-{name}.part-{os.getpid()}"
    try:
        part.mkdir()
        copied = []
        for f in [pathlib.PurePosixPath(UNION)] + seat_facts(work):
            if (work / f).is_file() and not (work / f).is_symlink():
                (part / f).parent.mkdir(parents=True, exist_ok=True)
                (part / f).write_bytes((work / f).read_bytes())
                copied.append(str(f))
        listed = f"artifacts: {' '.join(copied[1:])}\n"
        (part / ARTIFACTS).write_text(listed, encoding="utf-8")
        if split is not None:
            write_json(part / VOTE_ON, split)
        for t in SEAT_TREES:
            if (work / t).is_dir():
                (part / t).symlink_to((work / t).resolve(), target_is_directory=True)
        d.parent.mkdir(exist_ok=True)
        part.rename(d)
    finally:
        if os.path.lexists(part):
            shutil.rmtree(part)
    return d


def ballot(path, ids, rules=None, only=None):
    """({finding id: row}, [void lines]) of one seat; `ids` maps each finding of the
    union to its row. A ballot with any void line (a malformed row, a finding voted on
    twice, a finding not voted on, one kept as a duplicate of one it kills) or that
    cannot be read is no ballot at all: the seat did not vote (prompts/refuter.md).
    A seat with VOTE_ON (`only`) votes on those findings alone, and on no other."""
    seat_name = path.parent.name
    if not os.path.lexists(path):
        return {}, []
    try:
        lines = jsonl(path)
    except PanelError as exc:
        return {}, [f"{seat_name}: {exc}"]
    rows, void, count = {}, [], collections.Counter()
    for n, row in lines:
        why = ballot_problem(row, ids, rules)
        if not why and only is not None and row["id"] not in only:
            why = (
                f"id {row['id']!r} was decided before this seat: "
                f"it votes on the findings {VOTE_ON} lists alone"
            )
        if why:
            void.append(f"{seat_name}:{n}: {why}")
            continue
        count[row["id"]] += 1
        rows[row["id"]] = row
    void += [f"{seat_name}: {f} voted {n} times" for f, n in count.items() if n > 1]
    missing = sorted(set(ids if only is None else only) - set(count))
    if lines and missing and not void:
        # A ballot votes on every finding (prompts/refuter.md): one that stops short was
        # cut off, and its votes are not the reader's whole verdict.
        void.append(f"{seat_name}: no vote on {', '.join(missing)}")
    # One defect holds or it does not: a finding kept as the same defect as one this
    # ballot kills says both.
    void += [
        f"{seat_name}: {f} is kept as a duplicate of {r['duplicate_of']}, voted KILLED"
        for f, r in rows.items()
        if rows.get(r.get("duplicate_of"), {}).get("vote") == "KILLED"
    ]
    return ({} if void else rows), void


BALLOT_KEYS = (
    ("id", "vote", "why"),
    ("sev", "sev_why", "duplicate_of", "wrong", "class"),
)


def ballot_problem(row, ids, rules=None):
    """Why one ballot row is no vote, or ''; every value's type is checked first.
    `ids` maps each finding of the union to its row. A reference is to another finding
    of the union (`duplicate_of`). No word of a reader's is on the card: one seat's
    words are no panel's, so a vote's `why` is its record (the seat's ballot.jsonl)
    alone."""
    if not isinstance(row, dict):
        return "not a JSON object"
    why = keys_problem(row, *BALLOT_KEYS)
    if why:
        return why
    fid, sev, dup = row.get("id"), row.get("sev"), row.get("duplicate_of")
    if not isinstance(fid, str) or fid not in ids:
        return f"id {fid!r} is not in {UNION}"
    if dup == fid:
        return f"duplicate_of {dup!r} is the finding itself"
    if not isinstance(row.get("vote"), str) or row["vote"] not in VOTES:
        return "vote is not SURVIVED or KILLED"
    if not text(row.get("why")):
        return "why is not one line of text"
    if sev is not None and (not isinstance(sev, str) or sev not in SEVERITY):
        return f"sev {sev!r} is not a severity"
    if sev in IMPORTANT and ids[fid].get("basis") == "inferred":
        return f"sev {sev!r}: {INFERRED_IS_NO_IMPORTANT}"
    if row.get("sev_why") is not None and not text(row["sev_why"]):
        return "sev_why is not one line of text"
    if dup is not None and (not isinstance(dup, str) or dup not in ids):
        return f"duplicate_of {dup!r} is not another finding"
    if row.get("wrong") is not None:
        why = wrong_problem(row["wrong"])
        if why:
            return why
    cls = row.get("class")
    if cls is not None and (not text(cls) or (rules is not None and cls not in rules)):
        return f"class {cls!r} is not a rule derived for this PR ({RULES})"
    return row_keys_unread(row, ids[fid])


def wrong_problem(wrong):
    """Why a ballot's `wrong` is no mark, or '': a non-empty list of distinct parts of
    WRONG."""
    if (
        not isinstance(wrong, list)
        or not wrong
        or not all(isinstance(p, str) and p in WRONG for p in wrong)
        or len(set(wrong)) != len(wrong)
    ):
        return f"wrong {wrong!r} is not a list of distinct parts of {', '.join(WRONG)}"
    return ""


def row_keys_unread(row, finding):
    """Why a ballot row holds a key its vote leaves unread, or '': a KILLED row is the
    vote and its why alone (a severity, a fold or a part marked wrong of a finding it
    removes is read by nothing), and a SURVIVED row on an open finding of the last
    round its `sev`, `sev_why` and `duplicate_of` (its severity is the one it was
    carried with, and it folds only under a finding of this round that supersedes it,
    fold_hosts). A `sev_why` is read beside a raise alone, and a raise is read with
    its `sev_why` alone. A key nothing reads is refused, never
    dropped unseen; a null is no key, here as everywhere a row is read."""
    if row["vote"] == "KILLED":
        # A finding whose defect does not hold is off the card: which of its parts is
        # wrong is read by nothing either.
        extra, what = BALLOT_KEYS[1], "a KILLED row"
    elif finding.get("prior"):
        extra, what = (
            "sev",
            "sev_why",
            "duplicate_of",
            "class",
        ), "an open finding of the last round"
    else:
        sev = row.get("sev")
        raised = sev in RANK and RANK.index(sev) > RANK.index(finding["sev"])
        if row.get("sev_why") is not None and not raised:
            return "sev_why is read beside a sev above the finding's own alone"
        if raised and row.get("sev_why") is None:
            return "a sev above the finding's own needs its sev_why"
        return ""
    held = [k for k in extra if row.get(k) is not None]
    return f"{held[0]} on {what} is read by nothing" if held else ""


def severity_of(finding, alive):
    """The severity the SURVIVED votes give (a vote without one keeps the finder's),
    their median on RANK: decided by those who keep the finding -- a seat that killed
    it gives none -- and always decided, so a severity never waits for another reader.
    Where they are even, the finder's own held within the two middle ones: a severity
    moves only where more than half of those keeping it move it."""
    ranked = sorted(RANK.index(b.get("sev") or finding["sev"]) for b in alive)
    lo, hi = ranked[(len(ranked) - 1) // 2], ranked[len(ranked) // 2]
    return RANK[min(max(RANK.index(finding["sev"]), lo), hi)]


def wrong_counts(cast):
    """{part: [the seats keeping a finding that mark that part of its account wrong,
    the seats keeping it]} of each part (WRONG) at least one marks: the card says how
    the panel split, in its words, never a reader's -- a note for the author, which
    decides nothing, so no mark waits for another reader."""
    alive = [b for b in cast if b["vote"] == "SURVIVED"]
    said = [b.get("wrong") or () for b in alive]
    counts = {p: sum(p in s for s in said) for p in WRONG}
    return {p: [k, len(alive)] for p, k in counts.items() if k}


def class_of(finding, alive):
    """The rule a finding is posted under: the one a majority of the readers keeping it
    give (a vote without `class` keeps the finder's), else the finder's own -- a class
    moves only where more than half of them move it."""
    said = collections.Counter(b.get("class") or finding["class"] for b in alive)
    top, n = said.most_common(1)[0] if said else (finding["class"], 0)
    return top if alive and n >= kept_quorum(alive) else finding["class"]


def kept_quorum(alive):
    """How many of the SURVIVED votes decide the finding one they keep duplicates: a
    majority of them."""
    return len(alive) // 2 + 1


def marks(seat, guest, host):
    """Whether a seat's ballot keeps `guest` as a duplicate of `host`."""
    row = seat.get(guest, {})
    return row.get("vote") == "SURVIVED" and row.get("duplicate_of") == host


def fold_groups(up, votes):
    """The findings that stand (`up`, in the union's order) as groups of ids, each one
    defect, in that order. Two are one defect where a majority of the seats keeping
    either one marks them so, a mark either way round between them counting alike:
    which of two alike findings is the duplicate is arbitrary. The findings so joined,
    however the marks chain, are one group."""
    ids = [f["id"] for f in up]
    rows = list(votes.values())
    found = {f["id"]: f for f in up}

    def joined(a, b):
        if same_site(found[a], found[b]):
            return True
        for one in (a, b):
            keeping = [s for s in rows if s.get(one, {}).get("vote") == "SURVIVED"]
            said = sum(marks(s, a, b) or marks(s, b, a) for s in keeping)
            if keeping and said >= kept_quorum(keeping):
                return True
        return False

    group = {i: i for i in ids}

    def root(i):
        while group[i] != i:
            i = group[i]
        return i

    for n, a in enumerate(ids):
        for b in ids[n + 1 :]:
            if joined(a, b):
                group[root(b)] = root(a)
    return [[j for j in ids if root(j) == r] for r in dict.fromkeys(map(root, ids))]


def same_site(a, b):
    """Whether two new findings the panel posts are one defect by their place alone: the
    same rule (`class`) at the same line of the same file on the same side, or two
    finders' findings of the same rule on the same PR text field (PR_TEXT: a field is
    one finding of each rule, K1). Two finders filing one rule at one place are filing
    one defect, whether or not a reader marked it a duplicate; a finding open from the
    last round is never joined so."""
    if a.get("prior") or b.get("prior"):
        return False
    if a.get("class") != b.get("class") or a.get("file") != b.get("file"):
        return False
    if a.get("file") in PR_TEXT:
        return finder_of(a) != finder_of(b)
    line = a.get("line")
    return type(line) is int and line > 0 and all(
        a.get(k) == b.get(k) for k in ("side", "line")
    )


def finder_of(finding):
    """The finder number a new finding's id names (`r<round>.<k>.<n>`), or its id."""
    parts = str(finding.get("id")).split(".")
    return parts[1] if len(parts) == 3 else finding.get("id")


def doubted(cast):
    """Whether every reader keeping a finding -- two at least -- marks a detail of its
    problem wrong (WRONG): the panel keeps a defect none of its keepers vouches for as
    written, so the card shows it as a Nit, never an Important one."""
    alive = [b for b in cast if b["vote"] == "SURVIVED"]
    return len(alive) >= 2 and all("problem" in (b.get("wrong") or ()) for b in alive)


def fold_hosts(up, votes, groups):
    """{id: the finding it is shown under} of the findings that stand (`up`, in the
    union's order) that fold, by their groups (fold_groups): each shown under one host
    -- a verified one (a verified finding never folds into an inferred one), else an
    open finding of the last round, else the one more readers named as a host of the
    group's members, else the first. An open finding of the last round under a host of
    this round is superseded: the host restates it, verified where it only inferred.
    Under another open one (marks chained through this round's findings can join two)
    it stays open, folded into nothing."""
    ids = [f["id"] for f in up]
    rows = list(votes.values())
    found = {f["id"]: f for f in up}

    def verified(i):
        return found[i].get("basis") != "inferred"

    hosts = {}
    for group in groups:

        def standing(i, group=group):
            named = sum(any(marks(s, g, i) for g in group) for s in rows)
            return verified(i), bool(found[i].get("prior")), named, -ids.index(i)

        host = max(group, key=standing)
        for i in group:
            # An open finding folds only under one of this round, which supersedes it.
            both_open = found[i].get("prior") and found[host].get("prior")
            if i != host and not both_open:
                hosts[i] = host
    return hosts


def own_outcome(f, cast, quorum):
    """(outcome, severity) of one finding from its own votes alone: a new one posted
    where a majority keeps it, at the severity those keeping it give (severity_of); an
    open one of the last round keeps the severity it was carried with (decide)."""
    alive = [b for b in cast if b["vote"] == "SURVIVED"]
    if len(alive) >= quorum:
        if f.get("prior"):
            return "posted", f["sev"]
        sev = severity_of(f, alive)
        return "posted", "nit" if sev in IMPORTANT and doubted(cast) else sev
    if len(cast) - len(alive) >= quorum:
        return "killed", f["sev"]
    return "undecided", f["sev"]


def decide(found, votes, quorum):
    """([(finding, outcome, cast)], {id: the id the card shows it as}) of the new
    findings and the open ones of the last round (`prior`). A new one is posted |
    killed | undecided | duplicate | repeat: a finding folds only where its own votes
    post it, and only into the host of its group (fold_hosts) -- a posted finding (a
    duplicate) or an open finding of the last round still open (a repeat of it); a
    killed or undecided one stays so; the host takes the highest severity among its
    own and the folded survivors'. An open one of the last round is open | closed |
    undecided (PRIOR_OUTCOME) | superseded (kept, but folded under a host of this
    round, which carries it on): one still open is carried at the severity prior.jsonl
    carried it with, or a higher one folded into it. `quorum` is the votes a majority
    takes: one number, or {id: number} where seats were asked about some findings
    alone (VOTE_ON)."""
    cast = {
        f["id"]: [v[f["id"]] for v in votes.values() if f["id"] in v] for f in found
    }
    q = quorum if isinstance(quorum, dict) else collections.defaultdict(lambda: quorum)
    own = {f["id"]: own_outcome(f, cast[f["id"]], q[f["id"]]) for f in found}
    # What folds: a finding its own votes post, or one of the last round still open
    # (PRIOR_OUTCOME: posted, open); a killed or undecided one stays so.
    up = [f for f in found if own[f["id"]][0] == "posted"]
    # The finding each is shown under: its group's host, or itself.
    into = {f["id"]: f["id"] for f in found}
    hosts = fold_hosts(up, votes, fold_groups(up, votes))
    into |= hosts
    # The severities of the folded ones, by the host each is shown under.
    group = collections.defaultdict(list)
    for fid, host in hosts.items():
        group[host].append(own[fid][1])
    final = {}
    for f in found:
        outcome, sev = own[f["id"]]
        if f.get("prior"):
            outcome, sev = PRIOR_OUTCOME[outcome], f["sev"]
            if outcome in STANDING and into[f["id"]] != f["id"]:
                outcome = "superseded"
        if into[f["id"]] == f["id"] and outcome in ("posted", *STANDING):
            sev = max([sev, *group[f["id"]]], key=RANK.index)
        final[f["id"]] = (outcome, sev)
    out, shown_as = [], {}
    for f in found:
        outcome, sev = final[f["id"]]
        top = final.get(into[f["id"]], ("",))[0]
        if outcome == "posted" and top in STANDING:
            outcome = "repeat"
        elif outcome == "posted" and into[f["id"]] != f["id"] and top == "posted":
            outcome = "duplicate"
        decided = dict(f, sev=sev)
        if not f.get("prior") and outcome in ("posted", "duplicate", "repeat"):
            # The rule the readers keeping it post it under (class_of).
            alive = [b for b in cast[f["id"]] if b["vote"] == "SURVIVED"]
            decided["class"] = class_of(f, alive)
        if not f.get("prior") and sev == "nit" and doubted(cast[f["id"]]):
            alive = [b for b in cast[f["id"]] if b["vote"] == "SURVIVED"]
            # Shown as a Nit for the doubt alone: its readers' severity is Important.
            decided["doubted"] = severity_of(f, alive) in IMPORTANT
        counts = wrong_counts(cast[f["id"]])
        if counts:
            decided["wrong_counts"] = counts
        out.append((decided, outcome, cast[f["id"]]))
        # Where the card shows it: under the finding it folded into, or as itself.
        folded = outcome in ("duplicate", "repeat", "superseded")
        shown_as[f["id"]] = into[f["id"]] if folded else f["id"]
    return out, shown_as


def by_severity(findings, of=lambda f: f):
    """`findings` most severe first, each severity in the order given (stable); `of`
    the finding of an item. A carried finding's severity is as its block holds it, and
    one that is none ranks as still_line shows it, a warn."""

    def rank(item):
        sev = of(item).get("sev")
        return -RANK.index(sev if sev in RANK else "warn")

    return sorted(findings, key=rank)


def cap_nits(posted):
    """(the posted findings with at most MAX_NITS Nits, the Nits cut), most severe
    first; a cut finding takes what folded into it off the card with it."""
    kept, cut = [], []
    for finding in by_severity(posted):
        nits = sum(f["sev"] == "nit" for f in kept)
        (cut if finding["sev"] == "nit" and nits >= MAX_NITS else kept).append(finding)
    return kept, cut


def panel_notes(panel, rnd, rows, sat, quorum, cut, lasting):
    """The card's Panel line, the finders' differing Step 4 statuses, and the round-cap
    line when it applies: `lasting`, an Important defect the last round carried still
    holds under its own id. Every seat voted (the gate takes
    no card from fewer)."""
    said = collections.Counter(out for _, out, _ in rows)
    new = [f for f, _, _ in rows if not f.get("prior")]
    line = f"Panel: {len(panel['finders'])} finder(s)"
    if rnd.files is None:
        line += (
            f" ({code('no PR file list, so no file-scope or backbone-entry check')})"
        )
    if sat:
        line += f"; {len(sat)} verifier seat(s) ({', '.join(sat)}), {quorum} needed"
    else:
        line += "; no verifier seat: nothing to vote on"
    if len(sat) == 1:
        line += " (one reader: no severity was checked by a second)"
    # A finding is counted where the card shows it: a Nit the cap cuts is no posted
    # one, and a duplicate cut with the Nit it folded into is no folded one (an open
    # finding of the last round it superseded is counted in the last-round clause).
    dups = {f["id"] for f, out, _ in rows if out == "duplicate"}
    hidden = sum(x.get("id") in dups for f in cut for x in f.get("folded", ()))
    said["posted"] -= len(cut)
    said["duplicate"] -= hidden
    line += f"; {len(new)} found, {said['posted']} posted, {said['killed']} killed"
    for outcome, words in (
        ("duplicate", "folded into another"),
        ("repeat", "restated a finding still open"),
    ):
        line += f", {said[outcome]} {words}" if said[outcome] else ""
    if cut:
        ids = ", ".join(code(f["id"]) for f in cut)
        line += f", {len(cut)} Nit(s) over the cap of {MAX_NITS} not shown ({ids}"
        line += f"; {hidden} folded into them" if hidden else ""
        line += "; carried to the next round)"
    if len(rows) > len(new):
        line += (
            f"; {len(rows) - len(new)} open from the last round: {said['open']} still "
            f"open, {said['closed']} closed"
        )
        if said["superseded"]:
            line += f", {said['superseded']} superseded by a finding restating it"
    notes = [line]
    if rnd.number >= ROUND_CAP and lasting:
        notes.append(
            f"Round {rnd.number}: an Important defect the last round carried still "
            "holds -- reconsider the approach rather than patch it again."
        )
    return notes


# Why a new finding is not on the card, by its outcome (decide); a fold is on it, under
# the finding it folds into (folded_lines).
OFF_CARD = {
    "killed": "killed",
    "posted": f"over the cap of {MAX_NITS} Nits",
}


def filed_off_card(panel, rows, shown_as, shown):
    """A card line for each finding a rule was ruled FILED under (panel.json `filed`)
    that the card does not show -- killed, or cut by the Nit cap:
    that rule's concern would otherwise leave the card unsaid. A finding is on the card
    as decide's `shown_as` places it: itself, or the finding it folded into, so one
    folded into a finding that is off the card is off it too, for that one's reason."""
    outcome = {f["id"]: out for f, out, _ in rows}
    lines = []
    for fid, rules in sorted(panel.get("filed", {}).items()):
        host = shown_as.get(fid, fid)
        out = outcome.get(host)
        if out in OFF_CARD and host not in shown:
            lines.append(
                f"Filed under {code(fid)}, which is not on this card ({OFF_CARD[out]}): "
                f"{', '.join(rules)} -- re-check that rule's concern on its own."
            )
    return lines


def priors_after(rnd, rows):
    """(still open, closed) of the last round's open findings, each as that round's
    block carried it, by id: an open one is still open, at the severity the vote left
    it (decide), with what this panel's readers mark wrong in it (wrong_counts). A
    closed one is shown alone, with no mark: why a seat voted it KILLED is that seat's
    words, no panel's (its ballot.jsonl holds them)."""
    still, closed = [], []
    for f, out, _ in sorted(rows, key=lambda r: r[0]["id"]):
        if out not in (*STANDING, "closed"):
            continue
        carried = rnd.prior[f["id"]]
        if out in STANDING:
            kept = dict(carried, sev=f["sev"])
            kept |= {"wrong_counts": f["wrong_counts"]} if f.get("wrong_counts") else {}
            still.append(kept)
        elif out == "closed":
            closed.append(carried)
    return still, closed


def not_run(work, why):
    """Red, with no verdict.json and no card.md: nothing to post."""
    print(f"PANEL NOT RUN: {why}")
    clear(work, (CARD_MD, VERDICT))
    return 1


def seats(work):
    """The names of the seats `seat` made under WORK/seats, each a directory: every
    one launched, whether or not it wrote a ballot."""
    where = work / SEATS
    if not os.path.lexists(where):
        return []
    if where.is_symlink() or not where.is_dir():
        raise PanelError(f"{SEATS} is not a directory")
    names = sorted(p.name for p in where.iterdir())
    bad = [n for n in names if not plain_name(n) or (where / n).is_symlink()]
    bad += [n for n in names if not (where / n).is_dir()]
    if bad:
        raise PanelError(f"{SEATS}: {sorted(set(bad))!r} are not seats `seat` made")
    return names


def gate(work, extra=()):
    """Step 8: decide every finding from the ballots of every seat under WORK/seats,
    write panel_tally.json, and, only when every check passes, card.md and
    verdict.json. Its outputs are deleted first; any refusal, an `extra` argument, and
    any error at all, ends in not_run."""
    work = pathlib.Path(work)
    try:
        clear(work, GATE_OUT)
        if extra:
            raise PanelError(
                f"gate takes one <work> directory, not also {list(extra)!r}"
            )
        return vote(work)
    except REFUSALS as exc:
        return not_run(work, exc)


def vote(work):
    """The gate, in one pass over bytes read once; PanelError when union.jsonl,
    panel.json or a seat's union.jsonl is not what union makes of the finder
    directories now, no seat voted on a finding, the body is over budget, or the
    Scope line is not whole."""
    rnd = Round(work)
    said = read_bytes(work / PANEL)
    try:
        finders = json.loads(said.decode("utf-8"))["finders"]
    except (ValueError, KeyError, TypeError) as exc:
        raise PanelError(f"{PANEL} names no finders: {exc}") from exc
    if not (isinstance(finders, list) and all(isinstance(f, str) for f in finders)):
        raise PanelError(f"{PANEL}: finders is not a list of finder names")
    found, panel, cards = collect(work, finder_dirs(finders, work), rnd)
    made = jsonl_bytes(found)
    sat = seats(work)
    if said != json_bytes(panel):
        raise PanelError(f"{PANEL} is not what union makes of its finders")
    for where in [pathlib.Path(), *(pathlib.Path(SEATS, name) for name in sat)]:
        if read_bytes(work / where / UNION, where / UNION) != made:
            raise PanelError(f"{where / UNION} is not what union makes of the finders")
    ids = {f["id"]: f for f in found}
    votes, void, asked = {}, [], {}
    for name in sat:
        asked[name] = vote_on(work, name, ids)
        votes[name], bad = ballot(
            work / SEATS / name / BALLOT, ids, rnd.rules, asked[name]
        )
        void += bad
        if ids and not votes[name] and not bad:
            n = len(ids if asked[name] is None else asked[name])
            void.append(f"{name}: no {BALLOT} voting on {n} finding(s)")
    if void:
        # A seat the run launched whose ballot is missing or void is the operator's to
        # mend (that reader runs again, `check-ballot` first): no card is made from the
        # seats that remain, whose verdict would stand in for a panel that never sat.
        raise PanelError("BALLOT NOT TAKEN: " + "; ".join(void))
    if found and not sat:
        # Nothing is posted either way; red says the vote never happened, so the run
        # reports it instead of asking for one more reader of a panel that never sat.
        raise PanelError(
            f"PANEL NOT VOTED: {len(found)} finding(s) and no verifier ballot"
        )
    quorum = len(sat) // 2 + 1
    # A finding's majority is of the seats asked to vote on it: a seat with VOTE_ON was
    # seated for the findings left undecided alone.
    quorums = {
        fid: sum(a is None or fid in a for a in asked.values()) // 2 + 1 for fid in ids
    }
    rows, shown_as = decide(found, votes, quorums)
    # Every fold -- a duplicate into a posted finding, a repeat into one still open --
    # names the folded one and its place under the finding it folds into (folded_lines).
    folded = collections.defaultdict(list)
    for f, _, _ in rows:
        if shown_as[f["id"]] != f["id"]:
            folded[shown_as[f["id"]]].append(f)

    def shown(f):
        return annotate(f, folded[f["id"]], rnd.comments)

    decided = [
        {"id": f["id"], "outcome": o, "shown_as": shown_as[f["id"]], "votes": c}
        for f, o, c in rows
    ]
    write_json(work / TALLY, {"seats": list(sat), "quorum": quorum, "decided": decided})
    split = [f["id"] for f, o, _ in rows if o == "undecided"]
    if split:
        # No majority is the panel's to settle (one more reader), never the author's
        # to read as a verdict: no card until every finding is decided.
        raise PanelError(
            f"NO MAJORITY on {', '.join(split)} "
            f"({len(sat)} seat(s), {quorum} needed): "
            "seat another reader and run the gate again (each seat's "
            f"{SEATS}/<name>/{BALLOT} has its votes)"
        )
    candidates = [shown(f) for f, out, _ in rows if out == "posted"]
    posted, cut = cap_nits(candidates)
    still, closed = priors_after(rnd, rows)
    still = by_severity(shown(f) for f in still)
    closed = by_severity(closed)
    # An Important defect the last round carried that still holds: carried at an
    # Important severity, and kept under its own id -- only an inferred one, a Nit at
    # most, is ever superseded. A severity this round's group raises it to is no
    # severity it was carried with.
    lasting = any(
        rnd.prior[f["id"]].get("sev") in IMPORTANT
        for f, out, _ in rows
        if f.get("prior") and out in STANDING
    )
    notes = panel_notes(panel, rnd, rows, sat, quorum, cut, lasting)
    notes += filed_off_card(panel, rows, shown_as, {f["id"] for f in posted + still})
    carry = {
        "pr": rnd.meta.get("number"),
        "head": rnd.meta.get("headRefOid"),
        # The base tip a base-side line is at; a head-side one is at `head`.
        "base": rnd.trees["base"],
        "round": rnd.number,
        "open": [carried_fields(f, True) for f in posted + still]
        + [carried_fields(f, False) for f in cut],
    }
    v = verdict_of(rnd, (cards, panel), posted, (still, closed), notes, carry)
    body = render_card(v)
    if len(body) > BODY_CAP:
        raise PanelError(
            f"REVIEW BODY OVER BUDGET: card.md would be {len(body)} characters, over "
            f"{BODY_CAP} of a review body; nothing is cut"
        )
    if rnd.kept.get("whole") is not True:
        raise PanelError(f"SCOPE NOT WHOLE: {v['scope']}")
    # card.md first: a write that fails ends in not_run, which deletes both.
    write_whole(work / CARD_MD, body.encode("utf-8"))
    write_json(work / VERDICT, v)
    print(f"PANEL: {v['review']}; {notes[0]}")
    return 0


def skeleton(rnd):
    """steps.json as the run writes it into a finder's directory before the finder
    runs: every key step_problems asks for, with every entry this round requires (a
    disposition per open finding of the last round -- `{}` in round 1 --, the answers,
    the checks, an entry per backbone file, a verdict per derived rule),
    each value empty for the finder to fill. The one list of steps.json's keys: SKILL.md
    names none of them by heart."""
    return {
        "priors": {fid: {"disposition": "", "why": ""} for fid in rnd.prior},
        "answers": dict.fromkeys(ANSWERS, ""),
        "diagnostic": dict.fromkeys(CHECKS, ""),
        "core_files": {p: {"status": "", "why": ""} for p in rnd.backbone},
        "ledger": {r: {"verdict": "", "why": ""} for r in rnd.rules},
    }


def is_work(path):
    """Whether `path` is a run fetch.sh made: its RUN_MARK, written the moment fetch.sh
    takes the directory and on no list a seat copies, is a regular file in it. Not its
    facts: a run whose facts are gone or broken is still that run (its stale outputs are
    cleared and the step refused as not run), and a seat holds copies of them."""
    if not path:
        return False
    mark = pathlib.Path(path) / RUN_MARK
    return mark.is_file() and not mark.is_symlink()


def is_fetched(path):
    """Whether `path` is a run whose fetch finished: fetch.sh's last act is writing
    ARTIFACTS, whole (write_whole's rename), so a fetch cut short -- a kill, a network
    error, a closed pipe -- leaves a run without it, whatever else it wrote."""
    listed = pathlib.Path(path) / ARTIFACTS if path else None
    return is_work(path) and listed.is_file() and not listed.is_symlink()


def stage_of(work):
    """Where a run is: None (no run fetch.sh made: no RUN_MARK), "fetching" (its fetch
    has not finished: no ARTIFACTS), "fetched", or "unioned" (union has written the
    union and panel.json). Each is a file the step before wrote last and whole."""
    if not is_work(work):
        return None
    if not is_fetched(work):
        return "fetching"
    done = all(
        (pathlib.Path(work) / n).is_file() and not (pathlib.Path(work) / n).is_symlink()
        for n in (UNION, PANEL)
    )
    return "unioned" if done else "fetched"


# The stages each step runs at, the one place a step's place in the run is said:
# fetch.sh's own steps only while it fetches (once it has finished, a later list of
# facts would take a gate's card for one); a finder's check and union once it has; a
# seat and a reader's check of its ballot once there is a union to vote on; the gate
# at any stage after the fetch (it clears its own outputs, then refuses a run with no
# union as not run, so no earlier card is left).
STEP_STAGES = {
    "skeleton": ("fetching",),
    "artifacts": ("fetching",),
    "check": ("fetched", "unioned"),
    "union": ("fetched", "unioned"),
    "seat": ("unioned",),
    "check-ballot": ("unioned",),
    "gate": ("fetched", "unioned"),
}


def unfit_work(step, work):
    """Why `step` refuses `work` before it clears or writes anything there, or '':
    the run is not at a stage the step runs at (STEP_STAGES). Every step deletes or
    writes in <work>, so it must at least be a run fetch.sh made (an empty name is the
    cwd)."""
    stage, wants = stage_of(work), STEP_STAGES[step]
    if stage in wants:
        return ""
    if stage is None:
        says = f"is not a run fetch.sh made (no {RUN_MARK} in it)"
    elif stage == "fetching":
        says = (
            f"is a run whose fetch did not finish (no {ARTIFACTS}): fetch again into "
            "a new, empty directory"
        )
    elif "fetching" in wants:
        says = "is a run whose fetch has finished: fetch.sh's own steps are over"
    else:
        says = "is a run with no union yet: run `union` first"
    return f"<work> {str(work)!r} {says}"


def make_finders(work):
    """fetch.sh: every FINDERS directory, each with the skeleton's steps.json -- written
    once, never over a finder's own (PanelError when one is there)."""
    work = pathlib.Path(work)
    body = skeleton(Round(work))
    for name in FINDERS:
        path = work / name / STEPS
        if os.path.lexists(path):
            raise PanelError(
                f"{name}/{STEPS} exists: a finder's steps.json is written once"
            )
        path.parent.mkdir(exist_ok=True)
        write_json(path, body)


def facts_of(work):
    """Every file fetch.sh wrote into the run, as ARTIFACTS lists them: each regular
    file under `work`, by its path there, but the run's mark, the finders' and the
    seats' directories and the two trees (a finder's file is no fact; the trees are
    linked, never listed), and a write's `.part`. What fetch wrote is what is listed,
    with no hand-kept list to fall behind it."""
    work = pathlib.Path(work)
    skip = {RUN_MARK, ARTIFACTS, SEATS, *FINDERS, *SEAT_TREES}
    out = []
    for path in sorted(work.rglob("*")):
        rel = path.relative_to(work)
        if rel.parts[0] in skip or any(p.startswith(".") for p in rel.parts):
            continue
        if path.is_file() and not path.is_symlink():
            out.append(rel.as_posix())
    return out


# Every fact fetch.sh writes into every run, whatever the PR (SKILL.md Step 1, "The
# run's facts"): what the steps and the agents read. Those it writes only for some PRs
# -- a failed run's log, pr_issue.json, range_diff.txt -- are not here; facts_of lists
# whatever there is. _livefetch_test.sh holds this list to what fetch.sh writes.
FETCHED = (
    META,
    "ci/runs.json",
    CHECK_RUNS,
    REVIEWS,
    INLINE,
    "comments.txt",
    "pr.diff",
    SCOPE,
    PRIOR,
    "base_head.txt",
    "merge_target.txt",
    "applies.txt",
    "applies.json",
    RULES,
    "rules.txt",
    "rules_expanded.txt",
    "symbols.txt",
    "validation.txt",
    REQUIREMENT,
    "how_to_confirm.txt",
)


def write_facts(work):
    """fetch.sh's last act: ARTIFACTS, whole (write_whole), naming facts_of(work); a
    run holding it is a fetch that finished (is_fetched). It marks a fetch finished
    only when what it fetched is whole -- never on its caller's word: every fact fetch
    always writes is there (FETCHED), the run's facts read as every step reads them
    (Round), and every finder's steps.json is the skeleton, byte for byte, as the
    skeleton step writes it of these facts."""
    work = pathlib.Path(work)
    for name in FETCHED:
        path = work / name
        if not path.is_file() or path.is_symlink():
            raise PanelError(f"{name} is missing: the fetch did not finish")
    body = json_bytes(skeleton(Round(work)))
    for name in FINDERS:
        steps = work / name / STEPS
        if not steps.is_file() or steps.is_symlink() or read_bytes(steps) != body:
            raise PanelError(
                f"{name}/{STEPS} is not the skeleton fetch.sh writes: "
                "the fetch did not finish"
            )
    listed = f"artifacts: {' '.join(facts_of(work))}\n"
    write_whole(pathlib.Path(work) / ARTIFACTS, listed.encode("utf-8"))
    return listed


def main(argv):
    """skeleton <work> | artifacts <work> (fetch.sh's own)
    | check <work> <finder> | union <work> [finder...] | seat <work> <seat>
    | check-ballot <work> <seat> | gate <work>.
    A finder is one of FINDERS by name, a seat by the name `seat` gave it."""
    # A refusal may quote what a finder wrote, a path no encoding holds among it: it is
    # printed escaped, never a traceback in its place.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="backslashreplace")
    known = len(argv) >= 2 and argv[0] in STEP_STAGES
    unfit = unfit_work(argv[0], argv[1]) if known else ""
    if unfit:
        print(f"{argv[0]} failed: {unfit}", file=sys.stderr)
        return 1
    try:
        if len(argv) == 2 and argv[0] == "skeleton":
            make_finders(argv[1])
            return 0
        if len(argv) == 2 and argv[0] == "artifacts":
            print(write_facts(argv[1]), end="")
            return 0
        if len(argv) == 3 and argv[0] == "check":
            return check(argv[1], argv[2])
        if len(argv) >= 2 and argv[0] == "union":
            return union(argv[1], argv[2:] or None)
        if len(argv) == 3 and argv[0] == "seat":
            print(seat(argv[1], argv[2]))
            return 0
        if len(argv) == 3 and argv[0] == "check-ballot":
            return check_ballot(argv[1], argv[2])
        if len(argv) >= 2 and argv[0] == "gate":
            return gate(argv[1], argv[2:])
    except (PanelError, OSError) as exc:
        print(f"{argv[0]} failed: {exc}", file=sys.stderr)
        return 1
    print(main.__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
