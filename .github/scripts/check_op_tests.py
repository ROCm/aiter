# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Check new test entry points and new unchecked accuracy comparisons."""

import argparse
import ast
import subprocess
from collections import Counter
from pathlib import Path

from op_test_runner import DEFINITIONS, call_name, executable_nodes, test_runner


def tests_path(path):
    parts = Path(path).parts
    return (
        parts[0] in {"op_tests", "tests"}
        and Path(path).match("test_*.py")
        and not {"op_benchmarks", "tuners"}.intersection(parts[:-1])
    )


def call_is_checked(call, parents, sibling_statements):
    def check_expression(expr):
        return checked_expression(expr, lambda node: node is call)

    parent = call
    while parent in parents:
        parent = parents[parent]
        if isinstance(parent, ast.Assert):
            return check_expression(parent.test)
        if isinstance(parent, ast.If):
            return (parent.test is call or check_expression(parent.test)) and fails(
                parent.body
            )
        if isinstance(parent, (ast.Assign, ast.AnnAssign)):
            if parent.value is not call:
                return False
            targets = (
                parent.targets if isinstance(parent, ast.Assign) else [parent.target]
            )
            return any(
                isinstance(target, ast.Name)
                and assigned_ratio_is_checked(
                    target.id, sibling_statements.get(parent, ())
                )
                for target in targets
            )
        if isinstance(parent, (ast.stmt, *DEFINITIONS)):
            break
    return False


def checked_expression(expr, matches):
    """Recognize explicit tests of a ratio, excluding logging and assert messages."""
    if isinstance(expr, ast.Compare):
        return any(matches(operand) for operand in [expr.left, *expr.comparators])
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        return matches(expr.operand) or checked_expression(expr.operand, matches)
    if isinstance(expr, ast.BoolOp):
        return any(checked_expression(value, matches) for value in expr.values)
    return False


def fails(body):
    return any(
        isinstance(stmt, ast.Raise)
        or (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Attribute)
            and isinstance(stmt.value.func.value, ast.Name)
            and stmt.value.func.value.id == "pytest"
            and stmt.value.func.attr == "fail"
        )
        for stmt in body
    )


def assigned_ratio_is_checked(name, block):
    def matches(node):
        return (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id == name
        )

    if not block:
        return False
    statements, start = block
    for stmt in statements[start:]:
        if isinstance(stmt, ast.Assert) and checked_expression(stmt.test, matches):
            return True
        if (
            isinstance(stmt, ast.If)
            and fails(stmt.body)
            and (matches(stmt.test) or checked_expression(stmt.test, matches))
        ):
            return True
        if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)) or any(
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Store)
            and node.id == name
            for node in executable_nodes([stmt])
        ):
            break
    return False


def unchecked_comparisons(tree):
    parents = {}
    following = {}
    aliases = {"checkAllclose"}
    for node in ast.walk(tree):
        parents.update((child, node) for child in ast.iter_child_nodes(node))
        if isinstance(node, ast.ImportFrom) and node.module == "aiter.test_common":
            aliases.update(
                alias.asname
                for alias in node.names
                if alias.name == "checkAllclose" and alias.asname
            )
        for _, value in ast.iter_fields(node):
            if isinstance(value, list):
                following.update(
                    (stmt, (value, i + 1))
                    for i, stmt in enumerate(value)
                    if isinstance(stmt, (ast.Assign, ast.AnnAssign))
                )

    for call in ast.walk(tree):
        if (
            isinstance(call, ast.Call)
            and call_name(call.func) in aliases
            and not call_is_checked(call, parents, following)
        ):
            enclosing = []
            node = parents[call]
            while node in parents:
                if isinstance(node, DEFINITIONS) and hasattr(node, "name"):
                    enclosing.append(node.name)
                node = parents[node]
            fingerprint = (tuple(enclosing), ast.dump(call))
            yield call.lineno, fingerprint


def new_unchecked_lines(tree, old_tree):
    existing = Counter(
        fingerprint for _, fingerprint in unchecked_comparisons(old_tree)
    )
    for lineno, fingerprint in sorted(unchecked_comparisons(tree)):
        if existing[fingerprint]:
            existing[fingerprint] -= 1
        else:
            yield lineno


def git(*args):
    return subprocess.check_output(["git", *args])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="Git tree to compare against the working tree")
    args = parser.parse_args()

    failed = False
    # Treat renamed files as new so merged tests meet the same accuracy rules.
    changes = (
        git(
            "diff",
            "--name-status",
            "-z",
            "--no-renames",
            "--diff-filter=AM",
            args.base,
            "--",
            "op_tests",
            "tests",
        )
        .decode()
        .strip("\0")
        .split("\0")
    )
    for status, path in zip(changes[::2], changes[1::2]):
        if not tests_path(path):
            continue
        tree = ast.parse(Path(path).read_bytes(), filename=path)
        if status == "A" and test_runner(path, tree) is None:
            print(f"{path}: add a runnable script entry point or pytest cases")
            failed = True
        old_tree = (
            ast.parse(git("show", f"{args.base}:{path}"))
            if status == "M"
            else ast.Module(body=[])
        )
        for lineno in new_unchecked_lines(tree, old_tree):
            print(
                f"{path}:{lineno}: use assertAllclose or check the returned mismatch ratio"
            )
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
