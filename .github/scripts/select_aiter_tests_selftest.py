#!/usr/bin/env python3
"""Self-tests for select_aiter_tests.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).with_name("select_aiter_tests.py")


def load_module():
    spec = importlib.util.spec_from_file_location("select_aiter_tests", SCRIPT)
    if spec is None or spec.loader is None:
        raise AssertionError("could not load select_aiter_tests.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assert_contains(haystack: list[str], needle: str) -> None:
    if needle not in haystack:
        raise AssertionError(f"selection missing {needle}")


def assert_not_contains(haystack: list[str], needle: str) -> None:
    if needle in haystack:
        raise AssertionError(f"selection unexpectedly contains {needle}")


def main() -> int:
    selector = load_module()
    all_tests = set(selector.discover_aiter_tests())
    p0 = set(selector.read_list(selector.P0_FILE))
    p1 = {str(record["file"]) for record in selector.parse_p1_manifest(selector.P1_FILE)}

    if len(all_tests) != 339:
        raise AssertionError(f"expected 339 Standard tests, got {len(all_tests)}")
    if len(p0) != 70:
        raise AssertionError(f"expected 70 P0 tests, got {len(p0)}")
    if len(p1) != 202:
        raise AssertionError(f"expected 202 P1 tests, got {len(p1)}")
    if p0 - all_tests:
        raise AssertionError(f"P0 has unknown tests: {sorted(p0 - all_tests)[:5]}")
    if p1 - all_tests:
        raise AssertionError(f"P1 has unknown tests: {sorted(p1 - all_tests)[:5]}")

    selected, reason = selector.select_tests(all_tests, [], full_matrix=True)
    if reason != "full_matrix" or set(selected) != all_tests:
        raise AssertionError("full-matrix selection did not include every test")

    selected, reason = selector.select_tests(all_tests, ["docs/ci.md"], full_matrix=False)
    if reason != "p0_plus_impacted_p1" or set(selected) != p0:
        raise AssertionError("unrelated docs change should select only P0")

    selected, reason = selector.select_tests(
        all_tests, ["aiter/fused_moe.py"], full_matrix=False
    )
    if reason != "p0_plus_impacted_p1":
        raise AssertionError(f"unexpected reason for MoE source change: {reason}")
    assert_contains(selected, "op_tests/test_moe_dp_share_expert.py")
    assert_not_contains(selected, "op_tests/test_pa_v1.py")

    selected, reason = selector.select_tests(
        all_tests, ["aiter/moev2/engine.py"], full_matrix=False
    )
    if reason != "p0_plus_impacted_p1":
        raise AssertionError(f"unexpected reason for MoEv2 source change: {reason}")
    assert_contains(selected, "tests/test_moev2_engine.py")
    assert_not_contains(selected, "op_tests/test_pa_v1.py")

    selected, reason = selector.select_tests(
        all_tests, [".github/scripts/select_aiter_tests.py"], full_matrix=False
    )
    if reason != "fail_closed_all_p1":
        raise AssertionError(f"CI selector change did not fail closed: {reason}")
    if set(selected) != p0 | p1:
        raise AssertionError("fail-closed selection should include P0 and every P1")

    print("select_aiter_tests self-test passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
