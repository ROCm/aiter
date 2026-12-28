#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Step 0 triage (fetch.sh): derive which rule families apply, and check the PR's new imports.

Replaces Step 3's self-applied prose checklist. Emits only the matching rules so
the model reads the families a diff's paths call for instead of all of them.
Conservative: when a family cannot be decided from a path it is INCLUDED, never dropped.

Its input is git's, never pr.diff: the PR's files, their status and their added-line
counts are scope.json's (_scope.py, git's `-z` lists and numstat); its imports `ast` over
the blobs git holds at the merge base, the head and the merged tree (applies.json). No
file's text decides a family: every family is FAMILIES' row for the kinds of path the PR
changes, and every path is classified by `_aiter_triage.kind`, the one classifier: its
type, its areas and its top-level directory. What a diff's lines hold is the reviewer's
to read in the rule bodies the families expand to.
"""

import ast
import collections
import json
import pathlib
import sys
from collections import OrderedDict
from typing import NamedTuple

import _aiter_triage  # aiter-only: file type, areas, depth, tiers
import _panel  # the PR's paths on stdout as git's bytes (git_stdio)
import _rules_data  # the rules, one record per id
import _scope  # the PR's files and their blobs, from git

# scope.json's fields triage.py reads, each with the types _scope.record writes it as.
SCOPE_FIELDS = {"files": (dict, type(None)), "root": (str,), "head": (str, type(None))}
# A file's fields in scope.json `files`, each with its types.
CHANGE_FIELDS = {
    "additions": (int,),
    "status": (str,),
    "binary": (bool,),
    # {path: attribute value}, for exactly the change's paths (_aiter_triage.change_paths).
    _scope.REVIEW_DEPTH: (dict,),
    "from": (str, type(None)),
}
# git's status letters whose record names a source path (scope.json `from`).
TWO_PATHS = frozenset("RC")


def read_scope(scope_path):
    """scope.json as _scope.record writes it, or ScopeError naming the field that is
    missing or not of its type (SCOPE_FIELDS, CHANGE_FIELDS): no reader below meets a
    KeyError or a TypeError from a record it was handed, so one it raises is its own
    bug. OSError and a file that is no UTF-8 JSON propagate as they are."""
    kept = json.loads(pathlib.Path(scope_path).read_text(encoding="utf-8"))
    if not isinstance(kept, dict):
        raise _scope.ScopeError("scope.json is no JSON object")
    for field, types in SCOPE_FIELDS.items():
        if not isinstance(kept.get(field, ()), types):
            raise _scope.ScopeError(f"scope.json `{field}` is missing or no {types}")
    for path, change in (kept["files"] or {}).items():
        if not isinstance(change, dict) or not all(
            isinstance(change.get(f, ()), t) for f, t in CHANGE_FIELDS.items()
        ):
            raise _scope.ScopeError(f"scope.json `files` {path!r} is no file record")
        if (change["from"] is not None) != (change["status"] in TWO_PATHS):
            raise _scope.ScopeError(
                f"scope.json `files` {path!r}: a `from` with status "
                f"{change['status']!r} (a rename or copy has one, nothing else does)"
            )
        depths = change[_scope.REVIEW_DEPTH]
        if set(depths) != set(_aiter_triage.change_paths(path, change)) or not all(
            isinstance(v, str) for v in depths.values()
        ):
            raise _scope.ScopeError(
                f"scope.json `files` {path!r}: `{_scope.REVIEW_DEPTH}` is no attribute "
                "value for each of its paths"
            )
    return kept


def scoped_files(scope_path):
    """`rules`' input: the PR's files as _scope.py recorded them (scope.json `files`,
    git's own list, read from `-z` output), each with its added-line count (git's
    numstat), status letter (`--raw`), whether git reads it as binary (numstat's
    `-`), each of its paths' `review-depth` attribute (_scope.depth_attrs) and the path
    a rename was made from (`from`), as read_scope checked them; None when git could
    not name them.
    A name with a space, or one git quotes, is as it is."""
    kept = read_scope(scope_path)
    if kept["files"] is None:
        return None
    return OrderedDict(
        (
            path,
            {
                "added": change["additions"],
                "status": change["status"],
                "binary": change["binary"],
                "review_depth": change[_scope.REVIEW_DEPTH],
                "from": change["from"],
            },
        )
        for path, change in kept["files"].items()
    )


def head_source(scope_path):
    """content_facts' `source`: a path's blob at the PR's head (_scope.blob, git's), or
    None when scope.json names no head to read."""
    kept = read_scope(scope_path)
    if not kept["root"] or not kept["head"]:
        return None
    return lambda path: _scope.blob(kept["root"], kept["head"], path)


# Measured over 190 merged aiter PRs (main's first parent, 2026-10-01 to 2026-12-21),
# counting only NON-TEST files and added lines: files median 2, p75 6, p90 13; added
# lines median 51, p75 384, p90 1544 (tuned-config tables and generated kernel lists
# make the tail long). 500 is the line where the code-review literature, and this
# skill's own finding count, say one pass stops sweeping; it fires on 21% of them, 11
# files on 11%. Tests are excluded on both axes: a long table-driven test is not what a
# reviewer loses track of.
BIG_FILES, BIG_ADDED = 11, 500


def coverage_line(files):
    """One line for the card: whether a single pass can cover this diff."""
    return "  coverage: " + coverage_of(files)[1]


def coverage_of(files):
    """(whether one review pass covers the diff, the Coverage line's words): rules.json
    carries both, the first as the fact the card's verdict reads (a diff beyond one
    pass with nothing found is no LGTM), the second as the line it shows; tests counted
    on neither axis (BIG_ADDED)."""
    code = {
        path: f
        for path, f in files.items()
        if any(k.type != "test" for k in _aiter_triage.change_kinds(path, f))
    }
    nf = len(code)
    na = sum(f["added"] for f in code.values())
    if nf <= BIG_FILES and na <= BIG_ADDED:
        return True, f"{nf} files / {na} non-test added lines -- within one review pass"
    over = []
    if nf > BIG_FILES:
        over.append(f"{nf} files (p90 across 190 merged aiter PRs is 13)")
    if na > BIG_ADDED:
        over.append(f"{na} non-test added lines (p90 across 190 merged aiter PRs is 1544)")
    # The facts alone: the advice to split is the card's to give, in the round that
    # asks for it (_panel.Round.asks_split), never on a later round's LGTM.
    return False, "BEYOND ONE PASS -- " + "; ".join(over) + "."


# The path types a family counts (_aiter_triage.kind's `type`).
CODE = frozenset(("product", "test", "build"))
PRODUCT = frozenset(("product",))
EVERY = frozenset(("prose", "product", "test", "build"))


# A Triton launch's knobs, passed to a call as keywords (launch_knobs): every one the T3
# and T8 bodies name. And the content facts of a file that launches a Triton kernel,
# whether or not it imports triton.
LAUNCH_KNOBS = (
    "num_warps",
    "num_stages",
    "num_ctas",
    "waves_per_eu",
    "matrix_instr_nonkdim",
    "kpack",
)
TRITON_LAUNCH = ("triton", *(f"{k}=" for k in LAUNCH_KNOBS))


class Family(NamedTuple):
    """One rule family: its rules, and the paths that derive it, by `_aiter_triage.kind`
    and, with `facts` (content facts: a top-level package, or a launch knob's `<name>=`),
    by content_facts. It is derived when at least `at_least` of the PR's paths -- or of
    their top-level directories, with `per_top` -- have a type in `types`, are in area
    `area` (None: any path), in none of the areas `unless`, with `facts` hold one of
    them (or their head blob did not parse), and
    with `new_only` are added by the PR (is_new). `why` says why a family asked of
    product code is asked of only part of it (an area or `unless`): the aiter
    file or construct its rules are about, which product code elsewhere cannot reach;
    every such family carries one (triage_test)."""

    name: str
    rules: str
    area: str | None = None
    types: frozenset = CODE
    unless: frozenset = frozenset()
    at_least: int = 1
    per_top: bool = False
    facts: tuple = ()
    new_only: bool = False
    why: str = ""


# git's status letters for a path the merge base already has: modified, type changed,
# deleted. Any other status -- added, copied, renamed, one git may add later, or none
# known -- names a path new to the tree.
EXISTING = frozenset("MTD")


def is_new(change):
    """Whether the PR adds the path whose change (scoped_files' value) is `change`."""
    return change.get("status") not in EXISTING


# A diff with no code in it -- docs, the skill's own prose -- has no surface for any code
# family, but docs can lie and every PR has squash text: this row, when every path is
# prose (_aiter_triage.text_only), and NEW_FILE's when it adds one (derive).
TEXT_ONLY = Family("text-only", "K1 K2", types=frozenset(("prose",)))
# A temporary file is named however its author likes, a notes .md included: no name list
# holds them all. Asked of every file the PR adds (any status but git's M, T and D, the
# three that name a path already in the tree; no status known counts as added), prose
# alone or not.
NEW_FILE = Family("new-file", "HK1", types=EVERY, new_only=True)

# Every family derive can emit, in the order it emits them; the rule bodies are looked up by
# this table and nothing else. Where a family's defect cannot be told from a path, the
# row names the widest area its rules can apply to: a wrong family costs a rule body the
# reviewer finds does not apply, a missing one a check never asked.
FAMILIES = (
    # Tier 1 (SKILL.md's tier table): aiter fails to import or build when these break.
    Family(
        "tier1-backbone",
        "A2 D4 D5 E5",
        "tier1",
    ),
    # Tier 2: an op class every downstream consumes, and the dispatch that picks its kernel.
    Family(
        "tier2-shared-op",
        "A1 A2 B6 D5 E4",
        "tier2",
    ),
    # What a diff branches on, normalises, asserts or adds as a dispatch value is in its
    # text, which triage does not read: one checklist row, asked of every product file.
    Family("dispatch-and-state", "A3 B1 B3 B4 B7", None, PRODUCT),
    # An op's Python binding: its signature reaching the kernel, its fake (meta) function,
    # its compile_op, its contiguity contract, its downstream callers.
    Family(
        "ops-wrapper",
        "B6 D6 D7 D8 E1 E2 E4",
        "ops-wrapper",
        PRODUCT,
        why="these rules are about an op's Python binding and its compile_op, which "
        "live in aiter/ops/*.py and aiter/*.py",
    ),
    # Arch and dtype gates are written in any language and reached through names no list
    # holds whole: asked of every product file.
    Family("arch-dtype", "C1 C2 C3 C4 C5", None, PRODUCT),
    # Compiled kernel source: a sibling variant left unfixed, a new branch with no
    # regression test, an atomic on an uninitialised buffer, 32-bit offsets, a raw
    # pointer launch, a stream.
    Family(
        "kernel-source",
        "A1 A4 D1 D9 D14 G1",
        "kernel",
        PRODUCT,
        why="the compiled kernel trees csrc/, hsa/ and gradlib/; a Python kernel "
        "language is found by its import (the triton and flydsl rows)",
    ),
    # Python control flow in product code: a name bound on one branch only, a new default
    # path with no way back.
    Family(
        "python-control",
        "D1b D2",
        "python",
        PRODUCT,
        why="D1b and D2 are about Python control flow: a name bound on one branch, a "
        "default path an env var cannot roll back",
    ),
    # A tuned-config table a dispatch looks a shape up in.
    Family(
        "tuning-configs",
        "D3 HK4",
        "configs",
        PRODUCT,
        why="D3 and HK4 are about the tuned-config tables under aiter/configs/, hsa/ and "
        "aiter/ops/triton/configs/",
    ),
    # A header many translation units include: a struct layout another side pins.
    Family(
        "struct-abi",
        "D11",
        "header",
        PRODUCT,
        why="D11 is about a struct whose layout a header defines and another side pins",
    ),
    # FlyDSL: a product file that imports flydsl, wherever it lives, or one under a
    # FlyDSL directory (AREAS `flydsl`).
    Family("flydsl-import", "B8 D10 D10b D12 D13", None, PRODUCT, facts=("flydsl",)),
    Family(
        "flydsl-tree",
        "B8 D10 D10b D12 D13",
        "flydsl",
        PRODUCT,
        why="the FlyDSL kernel and host trees AREAS names, whose files need not import "
        "flydsl themselves",
    ),
    # Triton: a product file that imports triton, wherever it lives; a test is none -- it
    # pins a launch knob on purpose. A launch's config, knobs and grid are also where a
    # kernel another file defines is launched, which need not import triton: T3, T4, T6
    # and T8 are asked too of a file passing a call a launch knob (LAUNCH_KNOBS).
    Family("triton-mask-bounds", "B2 B5 T1 T2 T5", None, PRODUCT, facts=("triton",)),
    Family("triton-launch-cfg", "T3 T4", None, PRODUCT, facts=TRITON_LAUNCH),
    Family("triton-grid-map", "T6", None, PRODUCT, facts=TRITON_LAUNCH),
    Family("triton-launch-knob-hardcoded", "T8", None, PRODUCT, facts=TRITON_LAUNCH),
    # A weight variant added beside the original, and a producer/consumer handoff across
    # streams or a blocking queue: in any product file.
    Family("resource-duplication", "F1", None, PRODUCT),
    Family("blocking-queue", "G1b", None, PRODUCT),
    # Multi-GPU tests: one process group per default run, and the --full result.
    Family("multigpu-tests", "M1 M2", "multigpu-tests"),
    # Whether a performance claim carries its numbers, its shapes, its reproduction and the
    # cost a user pays: asked of every product change (P6 is the change nobody measured).
    Family("perf-evidence", "P1 P2 P3 P4 P5 P6", None, PRODUCT),
    # Test code: a reference that promotes to fp32, a test pytest collects nothing from, a
    # test that logs its verdict, print() for diagnostics.
    Family("test-hygiene", "HK10 HK12 HK12b HK16 HK19", "tests-tree", frozenset(("test",))),
    # Logging and import-time side effects in Python, product and test alike.
    Family("python-hygiene", "HK3 HK13 HK14 HK15 HK17 HK18", "python"),
    # A new op: its unit test, its develop=True, the Nth variant of an op family.
    Family(
        "new-op",
        "HK5 HK6 HK8",
        "ops-wrapper",
        PRODUCT,
        why="a new op is bound in aiter/ops/*.py or aiter/*.py",
    ),
    # A permanent AITER_* environment knob, read anywhere in product code.
    Family("env-knob", "HK9", None, PRODUCT),
    # A submodule pin under 3rdparty/.
    Family("submodule-pin", "HK20", "submodule", EVERY),
    # A new third-party dependency: the packaging, or a new top-level import.
    Family("new-dependency", "HK11", None, frozenset(("build", "product"))),
    NEW_FILE,
    Family("incomplete-code", "HK7"),
    # Three or more top-level directories.
    Family("scattered-diff", "HK2", types=EVERY, at_least=3, per_top=True),
    Family("generic-code", "A1 B1 D4"),
    # Family K (_rules_data K): REVIEW.md's checklist, asked of every PR that changes
    # anything but prose (a tests-only one too); a prose-only PR gets TEXT_ONLY's rows
    # instead (derive). Whether each check applies is the reviewer's.
    Family("review-md", "K1 K2 K3 K4 K5 K6 K7 K8 K9 K10 K11 K12 K13", types=EVERY),
)


def _holds(facts, got):
    """Whether a path whose content facts are `got` (None: its blob did not parse) holds
    one of `facts` (none asked: every path)."""
    return not facts or got is None or not got.isdisjoint(facts)


def fires(family, files, kinds, facts):
    """Whether `family` is derived for the PR's `files` ({path: change}), whose kinds
    are `kinds` ({path: its Kinds}, _aiter_triage.change_kinds: a rename counts by its
    source and its destination) and content facts `facts` (content_facts)."""
    counted = {
        k.top if family.per_top else path
        for path, ks in kinds.items()
        for k in ks
        if k.type in family.types
        and (family.area is None or family.area in k.areas)
        and not family.unless & k.areas
        and _holds(family.facts, facts.get(path, frozenset()))
        and (not family.new_only or is_new(files[path]))
    }
    return len(counted) >= family.at_least


# ------------------------------------------------------------------ content facts
# What a family or the depth needs of a file's content, read by `ast` from its head blob:
# the top-level packages a product Python file imports, the root of each absolute
# `import x.y` and `from x.y import z` (`x`), and `<name>=` for each LAUNCH_KNOBS name a
# call in it passes as a keyword. Nothing else is read: no attribute chain, no binding,
# no list of APIs -- a list of names is never complete, so it would miss one. A relative
# import names the file's own package, no top-level one. What `ast` cannot name
# (importlib.import_module, __import__, a keyword in a **mapping) is no fact.
def imported_roots(tree):
    """The top-level package of every absolute import in the module `tree`."""
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and not node.level:
            out.add(node.module.split(".")[0])
    return out


def launch_knobs(tree):
    """`<name>=` for each LAUNCH_KNOBS name a call in the module `tree` passes as a
    keyword (`=` is in no package name, so no import reads as one)."""
    return {
        f"{kw.arg}="
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        for kw in node.keywords
        if kw.arg in LAUNCH_KNOBS
    }


def content_facts(files, source):
    """{path: frozenset of content facts, or None when its head blob did not parse} for
    the PR's product files: imported_roots and launch_knobs of a Python file's head blob
    (`source(path)`: bytes, or None for no regular file there, which imports nothing).
    With no `source` -- no tree to read -- every product Python file is None: a family
    that needs an import is included, never dropped, and it counts toward depth."""
    out = {}
    for path, change in files.items():
        # A rename by its source and its destination alike (change_kinds).
        product = [
            k for k in _aiter_triage.change_kinds(path, change) if k.type == "product"
        ]
        if not product:
            continue
        if not any("python" in k.areas for k in product):
            out[path] = frozenset()
            continue
        data = source(path) if source else None
        tree = _parsed(data)
        if tree is None and (data is not None or source is None):
            out[path] = None
            continue
        found = imported_roots(tree) | launch_knobs(tree) if tree is not None else ()
        out[path] = frozenset(found)
    return out


def derive(files, facts=None):
    """[(family, rules)] for the PR's files: for a diff of prose alone TEXT_ONLY's row
    and NEW_FILE's where it adds a file, else every FAMILIES row the paths' kinds and
    content facts (content_facts; None: none read, so every product Python file is
    unparsed) derive, in table order."""
    kinds = {p: _aiter_triage.change_kinds(p, c) for p, c in files.items()}
    if _aiter_triage.text_only(_aiter_triage.named_paths(files)):
        rows = [TEXT_ONLY] + ([NEW_FILE] if fires(NEW_FILE, files, kinds, {}) else [])
        return [(f.name, f.rules) for f in rows]
    facts = content_facts(files, None) if facts is None else facts
    return [(f.name, f.rules) for f in FAMILIES if fires(f, files, kinds, facts)]


# Every rule id a family carries: the fallback set when derivation fails, and the ids
# _rules_data must hold a body for.
ALL_RULES = " ".join(
    dict.fromkeys(r for f in (TEXT_ONLY,) + FAMILIES for r in f.rules.split())
)


def derived_for(rule_id):
    """The sentence saying which paths derive `rule_id`, from the FAMILIES rows that
    carry it (and TEXT_ONLY's), or '' for none: the one source of every rule's
    derivation, never written by hand in _rules_data."""
    rows = [f for f in (TEXT_ONLY,) + FAMILIES if rule_id in f.rules.split()]
    said = [f"`{f.name}` ({condition(f)}{'; ' + f.why if f.why else ''})" for f in rows]
    return f"Derived by {', '.join(said)}.\n" if said else ""


def rule_text(rule):
    """One rule as the reviewer reads it: a housekeeping table row, else its bold heading
    line, the families that derive it (derived_for) and its body."""
    if "trigger" in rule:
        return (
            f"| {rule['id']} {rule['title']} | {rule['trigger']} | {rule['flag']} |\n"
        )
    return f"**{rule['id']} — {rule['title']}\n{derived_for(rule['id'])}{rule['body']}"


def expand_rules(rule_ids):
    """(text, emitted, unresolved): exactly the derived rules, looked up by id in
    _rules_data, each under its category heading and intro; housekeeping rows under
    their table's.
    """
    want = set(rule_ids)
    cats = {c["key"]: c for c in _rules_data.CATEGORIES}
    out, emitted, last = [], [], None
    rows = [r for r in _rules_data.RULES if r["id"] in want and "trigger" in r]
    for rule in _rules_data.RULES:
        if rule["id"] not in want or "trigger" in rule:
            continue
        if rule["category"] != last:
            last = rule["category"]
            # The category's intro is read with its rules: where to look, what a hit means.
            out.append(f"{cats[last]['heading']}\n{cats[last]['intro']}")
        out.append(rule_text(rule))
        emitted.append(rule["id"])
    if rows:
        head = cats[rows[0]["category"]]
        out.append(f"\n{head['heading']}\n{head['intro']}")
        out += [rule_text(r) for r in rows]
        emitted += [r["id"] for r in rows]
    unresolved = sorted(want - set(emitted))
    return "".join(out).rstrip() + "\n", emitted, unresolved


def condition(family):
    """The paths that derive `family`, in words (derived_for)."""
    if family is TEXT_ONLY:
        return "every path prose"
    where = f"area `{family.area}`" if family.area else "any path"
    out = f"{where}, {'/'.join(sorted(family.types))}"
    if family.unless:
        out += ", not " + "/".join(f"`{a}`" for a in sorted(family.unless))
    if family.facts:
        held = [
            f"passes a call `{f}`" if f.endswith("=") else f"imports `{f}`"
            for f in family.facts
        ]
        out += ", head blob " + " or ".join(held)
    if family.new_only:
        out += ", added by the PR"
    if family.at_least > 1:
        out += f", {family.at_least}+ {'top-level directories' if family.per_top else 'paths'}"
    return out


# ---------------------------------------------------------------- symbol sweep
# The first-party imports the PR adds, resolved against the tree git merged the PR's head
# into its merge target (applies.json `merged_tree`, git merge-tree --write-tree): the
# tree the PR lands as. A module the PR itself adds is in that tree; one deleted on the
# merge target since the PR's base is not (aiter#4994), so a hit is a rebase signal.
# Only what `ast` decides is said: an import, a file or a module it cannot decide is
# counted as not checked, never as resolved.
IMPORT_NODES = (ast.Import, ast.ImportFrom)
# What a module defines that makes its exports undecidable from its own text.
DYNAMIC = ("__getattr__", "__all__")


def _parsed(data):
    """The module `data` (bytes, or None for no file) parses to, or None: also for a
    file nested deeper than this Python's parser reaches (RecursionError, MemoryError:
    each CPython's own limit), which did not parse -- its file is Deep (content_facts)
    and not checked (sweep)."""
    if data is None:
        return None
    try:
        return ast.parse(data)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def _key(node):
    return ast.dump(node, include_attributes=False)


def new_imports(head_tree, base_tree):
    """The import statements of `head_tree` that `base_tree` (None: no file) does not
    hold as often, compared as `ast.dump` without positions: an import moved or merely
    reformatted is not new."""
    old = collections.Counter(
        _key(n)
        for n in (ast.walk(base_tree) if base_tree else ())
        if isinstance(n, IMPORT_NODES)
    )
    out = []
    for node in ast.walk(head_tree):
        if not isinstance(node, IMPORT_NODES):
            continue
        if old[_key(node)]:
            old[_key(node)] -= 1
        else:
            out.append(node)
    return out


def module_of(path, node):
    """The absolute module an ImportFrom in the file at `path` names (a relative one
    from the file's own package, its directory), or None when its dots climb past the
    top-level package (Python's "attempted relative import beyond top-level package":
    more dots than the package has parts)."""
    if not node.level:
        return node.module
    parts = list(pathlib.PurePosixPath(path).parent.parts)
    up = node.level - 1
    if up >= len(parts):
        return None
    base = parts[: len(parts) - up]
    return ".".join(base + ([node.module] if node.module else [])) or None


class Tree:
    """One commit's tree, as git ls-tree and cat-file report it (_scope.py)."""

    def __init__(self, root, rev):
        self.root, self.rev = root, rev

    def kind(self, path):
        """'blob', 'tree', 'commit' (a submodule) or None: what `path` reaches in the
        tree, its links followed as Python's import follows them (_scope.reached)."""
        reached = _scope.reached(self.root, self.rev, path)
        found = reached and _scope.entry(self.root, self.rev, reached)
        return found[1] if found else None

    def source(self, path):
        return _scope.blob(self.root, self.rev, path)

    def module(self, name):
        """The file that defines module `name`, where its links lead; '' for a
        namespace package (a directory with no __init__.py); None when the tree holds
        no such module."""
        rel = name.replace(".", "/")
        for cand in (f"{rel}.py", f"{rel}/__init__.py"):
            if self.kind(cand) == "blob":
                return _scope.reached(self.root, self.rev, cand)
        return "" if self.kind(rel) == "tree" else None

    def submodule(self, name):
        """The submodule (a gitlink, `commit` in the tree) that holds module `name` or
        one of its packages, or None: what it holds is another repository's tree, which
        this one does not show."""
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            rel = "/".join(parts[:i])
            for cand in (rel, f"{rel}.py"):
                if self.kind(cand) == "commit":
                    return cand
        return None

    def first_party(self, name):
        """Whether `name`'s top-level package or module is in this tree."""
        top = name.split(".")[0]
        return self.kind(top) == "tree" or self.kind(f"{top}.py") == "blob"


def bindings(tree):
    """The names a module binds at its top level (under a top-level if, try, with or
    for included), or None when what it exports is not decidable from its own text: a
    star import, a module `__getattr__`, an `__all__`."""
    names, todo = set(), list(tree.body)
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, IMPORT_NODES):
            if any(a.name == "*" for a in node.names):
                return None
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                names.add(node.id)
        elif not isinstance(node, (ast.Lambda, ast.comprehension)):
            todo.extend(ast.iter_child_nodes(node))
    return None if names.intersection(DYNAMIC) else names


def check_import(path, node, merged):
    """(state, [why it does not resolve]) of one import the PR adds: state `checked`, or
    `other` (not first-party), or `not checked: <why>`. A module in a submodule is not
    checked (Tree.submodule), never unresolved."""
    if isinstance(node, ast.Import):
        mods = [a.name for a in node.names if merged.first_party(a.name)]
        if not mods:
            return "other", []
        absent = [m for m in mods if merged.module(m) is None]
        subs = [s for s in map(merged.submodule, absent) if s]
        whys = [
            f"module '{m}' is not in the merged tree"
            for m in absent
            if not merged.submodule(m)
        ]
        if subs:
            return f"not checked: in the submodule {', '.join(subs)}", whys
        return "checked", whys
    mod = module_of(path, node)
    if mod is None:
        return "not checked: its dots climb out of the tree", []
    if not merged.first_party(mod):
        return "other", []
    where = merged.module(mod)
    if where is None and merged.submodule(mod):
        return f"not checked: in the submodule {merged.submodule(mod)}", []
    if where is None:
        return "checked", [f"module '{mod}' is not in the merged tree"]
    names = [a.name for a in node.names]
    if "*" in names:
        return "not checked: a star import", []
    defined = set()
    if where:
        tree = _parsed(merged.source(where))
        defined = bindings(tree) if tree is not None else None
        if defined is None:
            return f"not checked: what {where} exports is not decidable from it", []
    missing = [
        n for n in names if n not in defined and merged.module(f"{mod}.{n}") is None
    ]
    subs = [s for s in (merged.submodule(f"{mod}.{n}") for n in missing) if s]
    # As the Import branch: a name in a submodule is not checked, the others still are.
    whys = [
        f"'{n}' is bound neither in {where or mod.replace('.', '/') + '/'} "
        "nor as its submodule"
        for n in missing
        if not merged.submodule(f"{mod}.{n}")
    ]
    if subs:
        return f"not checked: in the submodule {', '.join(subs)}", whys
    return "checked", whys


def sweep(scope, merged_tree):
    """(unresolved [(path, import, why)], checked, files read, not checked [(path,
    why)], not first-party) over the PR's Python files at head."""
    root = scope["root"]
    head, base = Tree(root, scope["head"]), Tree(root, scope["merge_base"])
    merged = Tree(root, merged_tree)
    bad, checked, read, skipped, other = [], 0, 0, [], 0
    for path, change in scope["files"].items():
        if change["status"] == "D" or "python" not in _aiter_triage.kind(path).areas:
            continue
        if head.kind(path) == "commit":
            skipped.append((path, "a submodule"))
            continue
        tree = _parsed(head.source(path))
        if tree is None:
            skipped.append((path, "no regular file at head that parses as Python"))
            continue
        read += 1
        # A rename's imports at the merge base are its source's (_scope.base_path).
        was = _parsed(base.source(_scope.base_path(path, change)))
        for node in new_imports(tree, was):
            state, whys = check_import(path, node, merged)
            text = ast.unparse(node)
            bad += [(path, text, why) for why in whys]
            if state == "checked":
                checked += 1
            elif state == "other":
                other += 1
            else:
                skipped.append(
                    (path, f"`{text}`: {state.removeprefix('not checked: ')}")
                )
    return bad, checked, read, skipped, other


def render_symbols(scope, applies):
    """symbols.txt: each unresolved import, then what was checked and what was not."""
    if scope.get("files") is None:
        return "NOT CHECKED: git could not name the PR's files (scope.json)\n"
    tree = applies.get("merged_tree")
    if not tree:
        return (
            "NOT CHECKED: git did not merge the PR's head into its merge target "
            "(applies.json), so there is no merged tree to resolve its imports in\n"
        )
    bad, checked, read, skipped, other = sweep(scope, tree)
    out = [
        f"UNRESOLVED-IMPORT: {why}\n  added by {path}: {text}"
        for path, text, why in bad
    ]
    out.append(
        f"checked {checked} first-party import(s) the PR adds, in {read} Python "
        f"file(s), against the merged tree {tree[:12]}; {other} not first-party; "
        f"{len(skipped)} not checked" + (":" if skipped else "")
    )
    out += [f"  not checked: {path}: {why}" for path, why in skipped]
    return "\n".join(out) + "\n"


USAGE = """usage: triage.py rules <rules.json> <scope.json>
       triage.py symbols <scope.json> <applies.json>
       triage.py expand <rules.json>
       triage.py validation <scope.json> <validation_requirement.json>"""


def validation_mode(scope_path, out_path):
    """validation_requirement.json, and validation.txt's lines on stdout, from
    scope.json's files as read_scope checked them (_aiter_triage.validation)."""
    facts, lines = _aiter_triage.validation(read_scope(scope_path)["files"])
    _panel.write_json(out_path, facts)
    print("\n".join(lines))
    return 0


def rules_mode(facts, scope_path):
    """rules.txt on stdout and the same facts as rules.json (for _panel.py, so no reader
    has to find them in the text again). The PR's files are scope.json's, git's own list
    (_scope.py), each read from git path by path."""
    try:
        files = scoped_files(scope_path)
        content = content_facts(files or {}, head_source(scope_path))
        types = derive(files, content) if files else []
    except (
        OSError,
        json.JSONDecodeError,
        UnicodeDecodeError,
        _scope.ScopeError,
    ) as exc:
        # Never take the review down for its input, and never silently narrow it: a
        # scope.json or a blob this cannot read (a file, its JSON, a field read_scope
        # refused, git itself) falls back to the full rule set, the pre-derivation
        # behaviour. Anything else is this code's bug, and fails the run.
        print(
            f"  DERIVATION FAILED ({type(exc).__name__}: {exc}) -- falling back to all rules",
            file=sys.stderr,
        )
        print(f"    [derivation-failed     ] {ALL_RULES}")
        _aiter_triage.write_facts(facts, None, None, ALL_RULES.split(), [])
        return 0
    if not types:
        print("    [underivable           ] " + ALL_RULES)
        _aiter_triage.write_facts(facts, None, None, ALL_RULES.split(), [])
        return 0
    rules = sorted({r for _, rs in types for r in rs.split()})
    print(
        f"  files={len(files)}  types={len(types)}  rules={len(rules)}/{len(ALL_RULES.split())}"
    )
    depth = _aiter_triage.depth(files, content)
    print(coverage_line(files))
    print(f"  depth: {depth[0]} -- {depth[1]}")
    # A rename's tier is the stricter of its source's and its destination's.
    areas = {
        p: frozenset().union(*(k.areas for k in _aiter_triage.change_kinds(p, c)))
        for p, c in files.items()
    }
    tiers = {
        p: "TIER1" if "tier1" in a else "TIER2" if "tier2" in a else "TIER3"
        for p, a in areas.items()
    }
    _aiter_triage.write_facts(
        facts, coverage_of(files), depth, rules, [n for n, _ in types], tiers
    )
    for p, t in sorted(tiers.items()):
        if t != "TIER3":
            print(f"  backbone: {t} {p}")
    for n, rs in types:
        print(f"    [{n:20s}] {rs}")
    return 0


def expand_mode(facts):
    """The bodies of rules.json's rules; exit 1 naming any _rules_data lacks."""
    rule_ids = json.loads(pathlib.Path(facts).read_text(encoding="utf-8"))["rules"]
    text, emitted, missing = expand_rules(rule_ids)
    sys.stdout.write(text)
    if missing:
        # A derived rule with no body: the rule table drifted from the deriver.
        print(
            f"\nMISSING-RULE-TEXT: {' '.join(missing)} derived but not found in "
            "_rules_data.py",
            file=sys.stderr,
        )
        return 1
    print(f"\n({len(emitted)} rule bodies)", file=sys.stderr)
    return 0


def main(argv):
    _panel.git_stdio()
    if len(argv) == 3 and argv[0] == "rules":
        return rules_mode(*argv[1:])
    if len(argv) == 2 and argv[0] == "expand":
        return expand_mode(argv[1])
    if len(argv) == 3 and argv[0] == "validation":
        return validation_mode(*argv[1:])
    if len(argv) == 3 and argv[0] == "symbols":
        scope, applies = (
            json.loads(pathlib.Path(a).read_text(encoding="utf-8")) for a in argv[1:]
        )
        sys.stdout.write(render_symbols(scope, applies))
        return 0
    print(USAGE, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
