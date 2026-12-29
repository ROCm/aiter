#!/usr/bin/env python3
"""Self-tests for select_aiter_tests.py."""

from __future__ import annotations

import ast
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
        module.replace(".", "/") + ".py"
        for module in modules
        if module.startswith("aiter.")
    }


def main() -> int:
    selector = load_module()
    all_tests = set(selector.discover_aiter_tests())
    p0 = set(selector.read_list(selector.P0_FILE))
    p1 = {
        str(record["file"]) for record in selector.parse_p1_manifest(selector.P1_FILE)
    }

    if not p0 or not p1 or p0 & p1:
        raise AssertionError("P0 and P1 must be nonempty and disjoint")
    records = selector.parse_p1_manifest(selector.P1_FILE)
    if len(records) != len(p1) or len(selector.read_list(selector.P0_FILE)) != len(p0):
        raise AssertionError("duplicate test in selection manifest")
    if p0 - all_tests:
        raise AssertionError(f"P0 has unknown tests: {sorted(p0 - all_tests)[:5]}")
    if p1 - all_tests:
        raise AssertionError(f"P1 has unknown tests: {sorted(p1 - all_tests)[:5]}")

    for record in records:
        test = record["file"]
        for source in sorted(direct_sources(selector.ROOT / test)):
            if not (selector.ROOT / source).is_file() or selector.fail_closed([source]):
                continue
            if not any(
                selector.matches(source, pattern) for pattern in record["trigger_paths"]
            ):
                raise AssertionError(f"{test} missing trigger for {source}")

    for path in ("aiter/ops/gemm_op_a8w8.py", "aiter/ops/triton/sub/gemm.py"):
        if not selector.matches(path, "aiter/ops/**/*gemm*"):
            raise AssertionError(f"recursive glob did not match {path}")
    for source, test in (
        (
            "aiter/ops/gemm_op_a8w8.py",
            "op_tests/test_gemm_a8w8_blockscale_cktile_aq_rowmajor.py",
        ),
        (
            "aiter/ops/causal_conv1d_fwd_split_qkv.py",
            "op_tests/test_causal_conv1d_prefill_split_qkv.py",
        ),
        (
            "aiter/ops/fused_norm_rope_attn_rope_cast.py",
            "op_tests/test_fused_norm_rope_attn_rope_cast.py",
        ),
    ):
        selected, _ = selector.select_tests(all_tests, [source], full_matrix=False)
        assert_contains(selected, test)

    selected, reason = selector.select_tests(all_tests, [], full_matrix=True)
    if reason != "full_matrix" or set(selected) != all_tests:
        raise AssertionError("full-matrix selection did not include every test")

    selected, reason = selector.select_tests(
        all_tests, ["docs/ci.md"], full_matrix=False
    )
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

    workflow = (selector.ROOT / ".github/workflows/aiter-test.yaml").read_text(
        encoding="utf-8"
    )
    scope = workflow.split("  detect_aiter_test_scope:", 1)[1].split(
        ".github/workflows/*", 1
    )[0]
    for path in selector.FAIL_CLOSED_PATHS:
        if path.startswith(".github/workflows/") and path not in scope:
            raise AssertionError(f"scope filter skips {path}")
    for path in (
        ".github/scripts/select_aiter_tests.py",
        ".github/workflows/ci-config.yaml",
        ".github/aiter-test-selection/p1.yaml",
    ):
        selected, reason = selector.select_tests(all_tests, [path], full_matrix=False)
        if reason != "fail_closed_all_p1" or set(selected) != p0 | p1:
            raise AssertionError(f"{path} should select P0 and every P1")

    print("select_aiter_tests self-test passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
