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
    p0, p1 = selector.tiers(all_tests)
    full_only = set(selector.read_list(selector.FULL_ONLY_FILE))
    for path in (selector.P0_FILE, selector.FULL_ONLY_FILE):
        entries = selector.read_list(path)
        if len(entries) != len(set(entries)):
            raise AssertionError(f"duplicate entries in {path}")

    new_test = "op_tests/test_unclassified_example.py"
    new_gemm = "op_tests/test_gemm_example.py"
    if selector.module_tests({new_test, new_gemm}, set()) != {new_test}:
        raise AssertionError("only unclassified tests should run unconditionally")
    if new_gemm not in selector.module_tests({new_gemm}, {"csrc/kernels/gemm.cpp"}):
        raise AssertionError("missing module match for new GEMM test")
    selected, _ = selector.select_tests(all_tests, sorted(full_only), False)
    if full_only.intersection(selected):
        raise AssertionError("full-only tests selected on PR")
    selected, _ = selector.select_tests(
        all_tests, ["op_tests/test_batch_prefill.py"], False
    )
    assert_contains(selected, "op_tests/test_batch_prefill.py")

    for path in ("aiter/ops/gemm_op_a8w8.py", "aiter/ops/triton/sub/gemm.py"):
        if not selector.matches(path, "aiter/ops/**/*gemm*"):
            raise AssertionError(f"recursive glob did not match {path}")
    for source, test in (
        ("csrc/include/opus/example.hpp", "op_tests/test_quant_mxfp4_gemm_fused.py"),
        ("csrc/include/opus/example.hpp", "tests/test_flydsl_pull_mxfp8_ready.py"),
        (
            "aiter/ops/prefill_batch_metadata.py",
            "op_tests/test_causal_conv1d_prefill_split_qkv.py",
        ),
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
    if reason != "p0_plus_impacted_p1" or set(selected) != p0 | selector.module_tests(
        p1, set()
    ):
        raise AssertionError(
            "unrelated docs change should select only unconditional tests"
        )

    selected, reason = selector.select_tests(
        all_tests, ["aiter/fused_moe.py"], full_matrix=False
    )
    if reason != "p0_plus_impacted_p1":
        raise AssertionError(f"unexpected reason for MoE source change: {reason}")
    assert_contains(selected, "op_tests/test_moe_dp_share_expert.py")
    assert_not_contains(selected, "op_tests/test_batch_prefill.py")

    selected, reason = selector.select_tests(
        all_tests, ["aiter/moev2/engine.py"], full_matrix=False
    )
    if reason != "p0_plus_impacted_p1":
        raise AssertionError(f"unexpected reason for MoEv2 source change: {reason}")
    assert_contains(selected, "tests/test_moev2_engine.py")
    assert_not_contains(selected, "op_tests/test_batch_prefill.py")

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
        ".github/aiter-test-selection/modules.toml",
        ".github/aiter-test-selection/full_only.list",
    ):
        selected, reason = selector.select_tests(all_tests, [path], full_matrix=False)
        if reason != "fail_closed_all_p1" or set(selected) != p0 | p1:
            raise AssertionError(f"{path} should select P0 and every P1")

    print("select_aiter_tests self-test passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
