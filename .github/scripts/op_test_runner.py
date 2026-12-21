# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Select an operator test runner without importing GPU code."""

import argparse
import ast
from pathlib import Path

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
DEFINITIONS = (*FUNCTIONS, ast.ClassDef, ast.Lambda)

# These legacy scripts exercise operators directly at module scope.
LEGACY_SCRIPTS = {
    "op_tests/test_aiter_addInp.py",
    "op_tests/test_aiter_sigmoid.py",
}


def call_name(node):
    if isinstance(node, (ast.Name, ast.Attribute)):
        return node.id if isinstance(node, ast.Name) else node.attr
    return ""


def executable_nodes(statements):
    """Walk statements in their own scope, excluding definitions and dead ifs."""
    for node in statements:
        if isinstance(node, DEFINITIONS):
            continue
        yield node
        if isinstance(node, ast.If) and isinstance(node.test, ast.Constant):
            children = node.body if node.test.value else node.orelse
        else:
            children = ast.iter_child_nodes(node)
        yield from executable_nodes(children)


def is_main_guard(node):
    if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
        return False
    test = node.test
    if len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
        return False
    operands = (test.left, test.comparators[0])
    for left, right in (operands, operands[::-1]):
        if (
            isinstance(left, ast.Name)
            and left.id == "__name__"
            and isinstance(right, ast.Constant)
            and right.value == "__main__"
        ):
            return True
    return False


def has_main_work(statements, functions, seen=frozenset()):
    for node in executable_nodes(statements):
        if isinstance(node, ast.Assert):
            return True
        if not isinstance(node, ast.Call):
            continue
        name = call_name(node.func)
        if name in functions and isinstance(node.func, ast.Name):
            if name not in seen and has_main_work(
                functions[name].body, functions, seen | {name}
            ):
                return True
        elif name and name not in {
            "print",
            "exit",
            "SystemExit",
            "parse_args",
            "parse_known_args",
            "info",
            "warning",
        }:
            return True
    return False


def has_pytest_cases(tree):
    for node in tree.body:
        if isinstance(node, FUNCTIONS) and node.name.startswith("test"):
            return True
        if isinstance(node, ast.ImportFrom) and any(
            (alias.asname or alias.name).startswith("test_") for alias in node.names
        ):
            return True
        if isinstance(node, ast.ClassDef):
            methods = {
                method.name for method in node.body if isinstance(method, FUNCTIONS)
            }
            unittest_case = any(
                call_name(base).endswith("TestCase") for base in node.bases
            )
            pytest_case = node.name.startswith("Test") and not methods & {
                "__init__",
                "__new__",
            }
            if (unittest_case or pytest_case) and any(
                name.startswith("test") for name in methods
            ):
                return True
    return False


def test_runner(path, tree):
    if path in LEGACY_SCRIPTS:
        return "script"

    pytest_cases = has_pytest_cases(tree)
    if path.startswith(("tests/", "op_tests/triton_tests/", "op_tests/windows/")):
        return "pytest" if pytest_cases else None

    functions = {node.name: node for node in tree.body if isinstance(node, FUNCTIONS)}
    for node in tree.body:
        if is_main_guard(node) and has_main_work(node.body, functions):
            return "script"

    legacy_body = [node for node in tree.body if not is_main_guard(node)]
    for node in executable_nodes(legacy_body):
        if isinstance(node, ast.Assert):
            return "script"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            if (
                name in functions
                and name.startswith(("test", "run_", "check_"))
                and has_main_work(functions[name].body, functions)
            ):
                return "script"

    return "pytest" if pytest_cases else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    path = parser.parse_args().file
    runner = test_runner(
        path.as_posix(), ast.parse(path.read_bytes(), filename=str(path))
    )
    if runner is None:
        parser.exit(1, f"{path}: add a runnable script entry point or pytest cases\n")
    print(runner)


if __name__ == "__main__":
    main()
