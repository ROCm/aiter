#!/usr/bin/env python3
"""Select AITER Standard tests for PRs.

PR runs execute the always-on P0 list plus P1 tests whose trigger paths match
changed files. Main, scheduled and manual full-matrix runs pass --all and keep
the existing full Standard Test set. When CI selection logic itself changes,
the selector fails closed by adding every P1 test.
"""

from __future__ import annotations

import argparse
import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P0_FILE = ROOT / ".github" / "aiter-test-selection" / "p0.list"
P1_FILE = ROOT / ".github" / "aiter-test-selection" / "p1.yaml"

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


def parse_p1_manifest(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    current: dict[str, object] | None = None
    in_triggers = False

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if not line or line.lstrip().startswith("#"):
            continue
        stripped = line.strip()
        if stripped.startswith("- file: "):
            current = {"file": stripped.removeprefix("- file: "), "trigger_paths": []}
            records.append(current)
            in_triggers = False
        elif current is None:
            continue
        elif stripped == "trigger_paths:":
            in_triggers = True
        elif in_triggers and stripped.startswith("- "):
            current["trigger_paths"].append(stripped.removeprefix("- "))
        elif not raw.startswith("      - "):
            in_triggers = False

    return records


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


def select_tests(
    all_tests: set[str], changed_files: list[str], full_matrix: bool
) -> tuple[list[str], str]:
    p0 = set(read_list(P0_FILE))
    p1_records = parse_p1_manifest(P1_FILE)
    p1_files = {str(record["file"]) for record in p1_records}

    unknown = sorted((p0 | p1_files) - all_tests)
    if unknown:
        raise SystemExit(
            "Selection manifest lists files outside the Standard Test discovery set:\n"
            + "\n".join(f"  {path}" for path in unknown)
        )

    if full_matrix:
        return sorted(all_tests), "full_matrix"

    selected = set(p0)
    if fail_closed(changed_files):
        selected.update(p1_files)
        return sorted(selected), "fail_closed_all_p1"

    for record in p1_records:
        test_file = str(record["file"])
        triggers = list(record["trigger_paths"])
        if test_file in changed_files or any(
            matches(path, pattern) for path in changed_files for pattern in triggers
        ):
            selected.add(test_file)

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

    p0 = set(read_list(P0_FILE))
    p1 = {str(record["file"]) for record in parse_p1_manifest(P1_FILE)}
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
