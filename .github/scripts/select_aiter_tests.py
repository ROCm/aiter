#!/usr/bin/env python3
"""Select AITER Standard tests for PRs.

PRs run P0 plus P1 tests selected by module, direct import or test edits.
Unclassified tests run on every PR. Requires Python 3.11+ for tomllib.
Main, scheduled and manual runs pass --all for the full Standard suite.
Changes to CI selection logic select P0 and all P1.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
from functools import cache
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[2]
P0_FILE = ROOT / ".github" / "aiter-test-selection" / "p0.list"
FULL_ONLY_FILE = P0_FILE.with_name("full_only.list")
MODULES_FILE = P0_FILE.with_name("modules.toml")

EXPLICIT_AITER_FILES = (
    "op_tests/flydsl_tests/test_flydsl_allreduce_policy.py",
    "op_tests/flydsl_tests/test_flydsl_allreduce_rank_agreement.py",
    "op_tests/flydsl_tests/test_flydsl_quick_allreduce_codec.py",
    "op_tests/flydsl_tests/test_gemm2_valid_token_count.py",
    "op_tests/flydsl_tests/test_iod_layout.py",
    "op_tests/flydsl_tests/test_flydsl_gemm_a16w16_ring.py",
    "op_tests/flydsl_tests/test_flydsl_gemm_a16w16_cat_x_ring.py",
    "op_tests/cpp/test_pa_decode_gluon_aot.py",
    "tests/test_mega_moe_gfx1250_recipe.py",
    "tests/test_mega_moe_gfx950_route_plan.py",
    "tests/test_mha_recipes.py",
    "tests/test_flydsl_aot_cache.py",
    "tests/test_flydsl_aot_launch.py",
    "tests/test_mori_sdma_bitcode.py",
    "tests/test_ar_rmsnorm_routing.py",
    "tests/test_flydsl_pull_mxfp8_ready.py",
    "tests/test_iod_locality_realign.py",
    "tests/test_multigpu_args.py",
    "tests/test_flydsl_warm_up_windows.py",
)

# Changes here can affect selection, execution, wheel contents or all tests.
# Add all P1 tests in PRs rather than silently under-selecting.
FAIL_CLOSED_PATHS = (
    ".github/aiter-test-selection/**",
    ".github/scripts/select_aiter_tests.py",
    ".github/scripts/select_aiter_tests_selftest.py",
    "aiter/__init__.py",
    ".github/scripts/split_tests.sh",
    ".github/scripts/aiter_test.sh",
    ".github/scripts/aiter_build_input_hash.py",
    ".github/scripts/update_split_test_times.py",
    ".github/split-test-times/aiter.tsv",
    ".github/workflows/aiter-test.yaml",
    ".github/workflows/ci-config.yaml",
    "aiter/test_common.py",
    "setup.py",
    "requirements.txt",
    "pyproject.toml",
)


def read_list(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def discover_aiter_tests() -> list[str]:
    files = {
        p.relative_to(ROOT).as_posix() for p in (ROOT / "op_tests").glob("test_*.py")
    }
    files.update(EXPLICIT_AITER_FILES)
    files.update(
        p.relative_to(ROOT).as_posix() for p in (ROOT / "tests").glob("test_moev2_*.py")
    )
    files.update(
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / "tests").glob("test_moe_dispatch_snapshot.py")
    )
    return sorted(files)


@cache
def direct_sources(test: Path) -> set[str]:
    """Resolve static imports without loading GPU libraries."""
    modules = set()
    for node in ast.walk(ast.parse(test.read_bytes(), filename=str(test))):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            modules.add(node.module)
            modules.update(f"{node.module}.{alias.name}" for alias in node.names)
    return {
        module.replace(".", "/") + suffix
        for module in modules
        if module.startswith("aiter.")
        for suffix in (".py", "/__init__.py")
    }


def matches(path: str, pattern: str) -> bool:
    # fnmatch treats slashes literally. Allow **/ to consume zero directories
    # as well, while preserving existing cross-directory wildcard matches.
    return fnmatch.fnmatchcase(path, pattern) or (
        "**/" in pattern and matches(path, pattern.replace("**/", "", 1))
    )


def fail_closed(changed_files: list[str]) -> bool:
    return any(
        matches(path, pattern)
        for path in changed_files
        for pattern in FAIL_CLOSED_PATHS
    )


def tiers(all_tests: set[str]) -> tuple[set[str], set[str]]:
    p0 = set(read_list(P0_FILE))
    full_only = set(read_list(FULL_ONLY_FILE))
    unknown = (p0 | full_only) - all_tests
    if unknown or p0 & full_only or not p0:
        raise ValueError(
            f"Invalid test lists: unknown={sorted(unknown)}, overlap={sorted(p0 & full_only)}, P0={len(p0)}"
        )
    return p0, all_tests - p0 - full_only


def module_tests(p1: set[str], changed: set[str]) -> set[str]:
    rules = tomllib.loads(MODULES_FILE.read_text(encoding="utf-8"))
    unmatched = p1.copy()
    impacted = set()
    for name, rule in rules.items():
        if set(rule) != {"sources", "tests"} or not all(
            isinstance(patterns, list)
            and patterns
            and all(isinstance(p, str) and p for p in patterns)
            for patterns in rule.values()
        ):
            raise ValueError(f"Invalid module rule: {name}")
        tests = {
            test
            for test in p1
            if any(matches(test, pattern) for pattern in rule["tests"])
        }
        unmatched -= tests
        if any(
            matches(path, pattern) for path in changed for pattern in rule["sources"]
        ):
            impacted.update(tests)
    # A new or renamed test must never disappear just because it lacks a rule.
    return impacted | unmatched


def select_tests(
    all_tests: set[str], changed_files: list[str], full_matrix: bool
) -> tuple[list[str], str]:
    if full_matrix:
        return sorted(all_tests), "full_matrix"

    p0, p1 = tiers(all_tests)
    if fail_closed(changed_files):
        return sorted(p0 | p1), "fail_closed_all_p1"

    changed = set(changed_files)
    selected = p0 | (changed & p1) | module_tests(p1, changed)
    if any(path.startswith("aiter/") and path.endswith(".py") for path in changed):
        for test in p1 - selected:
            if changed & direct_sources(ROOT / test):
                selected.add(test)
    return sorted(selected), "p0_plus_impacted_p1"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--all", action="store_true", help="select the full Standard suite"
    )
    parser.add_argument(
        "--changed-files",
        default="",
        help="newline-delimited changed files for PR impacted-test selection",
    )
    parser.add_argument("--output", default="selected_aiter_tests.list")
    args = parser.parse_args()

    all_tests = set(discover_aiter_tests())
    changed_files = read_list(Path(args.changed_files)) if args.changed_files else []
    selected, reason = select_tests(all_tests, changed_files, args.all)

    Path(args.output).write_text("\n".join(selected) + "\n", encoding="utf-8")

    p0, p1 = tiers(all_tests)
    selected_p1 = sorted(set(selected) & p1)
    print(f"AITER selection reason: {reason}")
    print(f"AITER selected tests: {len(selected)} of {len(all_tests)}")
    print(f"AITER selected P0: {len(set(selected) & p0)} of {len(p0)}")
    print(f"AITER selected P1: {len(selected_p1)} of {len(p1)}")
    for test in selected_p1:
        print(f"  impacted P1: {test}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
