# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The names the moev2 docs refer to still exist.

The docs define nothing twice: they name the symbol whose docstring holds a definition
(`aiter/moev2/GLOSSARY.md`). This checks every backticked name in the glossary, the
README, the add-a-kernel tutorial and the moev2 docstrings and comments, so a rename
or a removal fails here instead of leaving a reference behind:

- `x.py` or `dir/x.py`: some file of the repo;
- `module.name[.attr]` (a moev2 module by its dotted path or its unique basename):
  the module defines the name, and the class the attribute; a variable named like
  its module (`plan.covering`) may name the attribute of any class there; with the
  `aiter.moev2.` prefix, the module must exist at that dotted path (or
  `aiter/moev2/__init__.py` define the name);
- `Class.attr` (a moev2 class): the class or a base inside moev2 has the attribute,
  a method, a class attribute or a `self.attr` it assigns;
- `family.stage` (a segment name, e.g. `mxmoe.gemm1_unsorted`): some segment has it.

Other backticked text (bare names, values, expressions, environment variables) is not
checked.

NOTE: part of the aiter.moev2 migration (under active development, not graduated).
Please coordinate changes with the moev2 owners (@qli88). See aiter/moev2/README.md.
"""

import ast
import collections
import functools
import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[1]
MOEV2 = REPO / "aiter" / "moev2"
TUTORIAL = "docs/moev2_add_a_moe_kernel.md"
DOCS = ("aiter/moev2/GLOSSARY.md", "aiter/moev2/README.md", TUTORIAL)

# Names that do not exist on purpose, by the file naming them.
NOT_YET = {
    TUTORIAL: {
        # Phase 5: the tuner, the profile tier and the tuned-table conversion.
        "resolver.build",
        "resolver.pick",
        "resolver.default_plan",
        "resolver.candidate_row",
        "ranking.requires_tuned",
        "overrides.lookup",
        "defaults.tunable",
        "aiter.moev2.paths.outcomes",
        "aiter/moev2/tuning/candidates.py",
        "aiter/moev2/tuning/refit_ranking.py",
        "tests/test_moev2_tuning.py",
        "tests/moe_dispatch/cross_checkout.py",
        "build_checks.py",
        "param_space_checks.py",
        "row_params_checks.py",
        "convert_tables.py",
        # The tutorial's hypothetical Acme kernel.
        "aiter/moev2/segments/acme.py",
        "aiter/ops/acme_moe.py",
        "tests/test_moev2_acme.py",
    },
    # A file of vLLM, not of this repo.
    "aiter/moev2/routing/shared_route.py": {"vllm/models/deepseek_v4/amd/mega_moe.py"},
}


class _Index:
    def __init__(self):
        py = [
            p
            for d in ("aiter", "csrc", "tests", "op_tests")
            for p in (REPO / d).rglob("*.py")
        ]
        self.relpaths = {str(p.relative_to(REPO)) for p in py}
        self.basenames = {p.name for p in py}
        self.trees = {f: ast.parse(f.read_text()) for f in sorted(MOEV2.rglob("*.py"))}
        self.canonical = {}  # dotted path below aiter.moev2 -> file
        by_basename = collections.defaultdict(list)
        for f in self.trees:
            rel = f.relative_to(MOEV2).with_suffix("")
            parts = rel.parts[:-1] if rel.name == "__init__" else rel.parts
            if parts:
                self.canonical[".".join(parts)] = f
                by_basename[parts[-1]].append(f)
        # Abbreviated references may name a module by its unique basename too.
        self.modules = dict(self.canonical)
        for name, fs in by_basename.items():
            if len(fs) == 1:
                self.modules.setdefault(name, fs[0])
        self.toplevel = {f: _top_names(t) for f, t in self.trees.items()}
        self.classes = collections.defaultdict(list)
        self.segments = set()
        for tree in self.trees.values():
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    self.classes[node.name].append(node)
                    self.segments |= _segment_names(node)
        self.families = {s.split(".")[0] for s in self.segments if "." in s}

    def has_attr(self, cls, attr, seen=()):
        """True if a moev2 class `cls` has `attr`, or a base outside moev2 may."""
        for node in self.classes[cls]:
            if attr in _class_attrs(node):
                return True
            for base in node.bases:
                name = getattr(base, "id", None) or getattr(base, "attr", None)
                if name not in self.classes:
                    return True
                if name not in seen and self.has_attr(name, attr, seen + (cls,)):
                    return True
        return False

    def error(self, token):
        """Why `token` names nothing, or None (also for text that is not a name)."""
        name = _normalize(token)
        if re.fullmatch(r"[\w./-]+\.py", name):
            if name in self.basenames or name in self.relpaths:
                return None
            if any(r.endswith("/" + name) for r in self.relpaths):
                return None
            return "no such file"
        if not re.fullmatch(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)+", name):
            return None
        parts = name.split(".")
        explicit = parts[:2] == ["aiter", "moev2"]
        if explicit:
            parts = parts[2:]
        elif parts[0] == "aiter":
            return None
        if not parts:
            return None
        if name in self.segments:
            return None
        modules = self.canonical if explicit else self.modules
        for i in range(len(parts), 0, -1):
            f = modules.get(".".join(parts[:i]))
            if f is None:
                continue
            rest = parts[i:]
            if not rest:
                return None
            if rest[0] in self.toplevel[f]:
                if (
                    len(rest) > 1
                    and rest[0] in self.classes
                    and not self.has_attr(rest[0], rest[1])
                ):
                    return f"{rest[0]} has no {rest[1]}"
                return None
            if i == 1 and any(
                self.has_attr(n.name, rest[0])
                for n in ast.walk(self.trees[f])
                if isinstance(n, ast.ClassDef)
            ):
                return None
            if parts[0] in self.families:
                return "no segment has this name"
            return f"{f.relative_to(MOEV2)} has no {rest[0]}"
        if explicit:
            if parts[0] in self.toplevel[MOEV2 / "__init__.py"]:
                return None
            return f"no module aiter.moev2.{parts[0]}"
        if parts[0] in self.classes:
            return (
                None
                if self.has_attr(parts[0], parts[1])
                else f"{parts[0]} has no {parts[1]}"
            )
        if parts[0] in self.families:
            return "no segment has this name"
        return None


def _normalize(token):
    return re.sub(r"\(.*$", "", token.strip()).rstrip(".")


def _top_names(tree):
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names |= {
                n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)
            }
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {(a.asname or a.name).split(".")[0] for a in node.names}
    return names


def _class_attrs(node):
    attrs = set()
    for item in node.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            attrs.add(item.name)
        elif isinstance(item, (ast.Assign, ast.AnnAssign)):
            targets = item.targets if isinstance(item, ast.Assign) else [item.target]
            attrs |= {t.id for t in targets if isinstance(t, ast.Name)}
    for n in ast.walk(node):
        if (
            isinstance(n, ast.Attribute)
            and isinstance(n.ctx, ast.Store)
            and getattr(n.value, "id", None) == "self"
        ):
            attrs.add(n.attr)
    return attrs


def _segment_names(node):
    return {
        item.value.value
        for item in node.body
        if isinstance(item, ast.Assign)
        and any(getattr(t, "id", None) == "name" for t in item.targets)
        and isinstance(item.value, ast.Constant)
        and isinstance(item.value.value, str)
    }


@functools.cache
def _index():
    return _Index()


def _references():
    """`(file, token)` for every backticked token of the docs and moev2's prose."""
    refs = set()
    for doc in DOCS:
        refs |= {(doc, t) for t in re.findall(r"`([^`\n]+)`", (REPO / doc).read_text())}
    for f, tree in _index().trees.items():
        text = [
            ast.get_docstring(n) or ""
            for n in ast.walk(tree)
            if isinstance(
                n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            )
        ]
        text += re.findall(r"#[^\n]*", f.read_text())
        rel = str(f.relative_to(REPO))
        refs |= {(rel, t) for s in text for t in re.findall(r"`([^`\n]+)`", s)}
    return sorted(refs)


def test_doc_references_exist():
    index = _index()
    bad = []
    for where, token in _references():
        if _normalize(token) in NOT_YET.get(where, ()):
            continue
        error = index.error(token)
        if error:
            bad.append(f"{where}: `{token}`: {error}")
    assert not bad, "references to names that do not exist:\n" + "\n".join(bad)


def test_an_explicit_moev2_reference_needs_its_module():
    index = _index()
    assert index.error("aiter.moev2.does_not_exist.foo") == (
        "no module aiter.moev2.does_not_exist"
    )
    assert index.error("aiter.moev2.dispatch.plan.MoePlan") is None
    assert index.error("aiter.moev2.dispatch.plan.NoSuchName") == (
        "dispatch/plan.py has no NoSuchName"
    )


def test_an_explicit_moev2_reference_does_not_take_a_basename_alias():
    """`plan` is `dispatch/plan.py`'s unique basename: an abbreviated reference may use
    it, a fully qualified one names the module by its dotted path."""
    index = _index()
    assert index.modules["plan"] == index.canonical["dispatch.plan"]
    assert index.error("plan.MoePlan") is None
    assert index.error("aiter.moev2.plan.MoePlan") == "no module aiter.moev2.plan"


def test_not_yet_names_are_still_missing():
    """A name in `NOT_YET` that now exists, or that no doc names any more, leaves it."""
    index = _index()
    named = collections.defaultdict(set)
    for where, token in _references():
        named[where].add(_normalize(token))
    stale = [
        f"{where}: `{name}`"
        for where, names in NOT_YET.items()
        for name in sorted(names)
        if name not in named[where] or index.error(name) is None
    ]
    assert not stale, "remove from NOT_YET:\n" + "\n".join(stale)
