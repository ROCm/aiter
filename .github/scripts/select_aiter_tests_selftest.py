#!/usr/bin/env python3
"""Self-tests for select_aiter_tests.py."""

from __future__ import annotations

import importlib.util
import subprocess
import tempfile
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


def check_workflow(selector, workflow: str, all_tests: set[str]) -> None:
    step = workflow.split("  split_aiter_tests:", 1)[1].split(
        "      - name: Build standard test matrix", 1
    )[0]
    required = (
        "PR_NUMBER: ${{ github.event.pull_request.number }}",
        'if [ -z "${PR_NUMBER:-}" ]; then\n            args+=(--all)\n          else',
        "gh api --paginate",
        "repos/${GITHUB_REPOSITORY}/pulls/${PR_NUMBER}/files",
        ".[] | .filename, (.previous_filename // empty)",
        "> changed_aiter_files.list",
        "args+=(--changed-files changed_aiter_files.list)",
        'python3 .github/scripts/select_aiter_tests.py "${args[@]}"',
        "--test-type aiter --select-file selected_aiter_tests.list",
    )
    for fragment in required:
        if fragment not in step:
            raise AssertionError(f"missing Aiter selection wiring: {fragment}")

    # Compare against a real unfiltered split, independently of --list-only.
    plan = subprocess.check_output(
        [
            "bash",
            ".github/scripts/split_tests.sh",
            "--test-type",
            "aiter",
            "--shards",
            "8",
            "--dry-run",
        ],
        cwd=selector.ROOT,
        text=True,
    )
    files = [
        line.split("] ", 1)[1] for line in plan.splitlines() if line.startswith("  [")
    ]
    if sorted(files) != sorted(all_tests):
        raise AssertionError("selector inventory differs from unfiltered shards")


def main() -> int:
    selector = load_module()
    all_tests = set(selector.discover_aiter_tests())
    p0, p1 = selector.tiers(all_tests)
    full_only = set(selector.read_list(selector.FULL_ONLY_FILE))
    for path in (selector.P0_FILE, selector.FULL_ONLY_FILE):
        entries = selector.read_list(path)
        if len(entries) != len(set(entries)):
            raise AssertionError(f"duplicate entries in {path}")

    # Reference-only edits should add just their consumers to the baseline.
    baseline, _ = selector.select_tests(all_tests, [], False)
    for helper, consumers in (
        (
            "op_tests/msa_nvfp4_ref.py",
            {
                "op_tests/test_msa_block_select_nvfp4.py",
                "op_tests/test_msa_block_select_decode_grid.py",
            },
        ),
        (
            "op_tests/triton_tests/utils/causal_conv1d_update_refs.py",
            {"op_tests/test_flydsl_causal_conv1d_update.py"},
        ),
    ):
        selected, _ = selector.select_tests(all_tests, [helper], False)
        if set(selected) - set(baseline) != consumers:
            raise AssertionError(f"unexpected reference consumers for {helper}")

    gated = "op_tests/test_gated_rmsnorm_fp8_quant.py"
    kernel = "csrc/kernels/gated_rmsnorm_quant_kernels.cu"
    selected, reason = selector.select_tests(all_tests, [kernel], False)
    if gated not in p1 or reason != "p0_plus_impacted_p1":
        raise AssertionError("gated RMSNorm must be an impacted P1 test")
    assert_contains(selected, gated)
    assert_not_contains(baseline, gated)

    selected, _ = selector.select_tests(all_tests, ["aiter/ops/quant.py"], False)
    assert_contains(selected, "op_tests/test_moe_dp_share_expert.py")
    assert_not_contains(selected, "tests/test_moev2_engine.py")

    new_test = "op_tests/test_unclassified_example.py"
    new_gemm = "op_tests/test_gemm_example.py"
    if selector.module_tests({new_test, new_gemm}, set()) != {new_test}:
        raise AssertionError("only unclassified tests should run unconditionally")
    if new_gemm not in selector.module_tests({new_gemm}, {"csrc/kernels/gemm.cpp"}):
        raise AssertionError("missing module match for new GEMM test")
    edited = "op_tests/test_moe.py"
    for extra in ([], ["setup.py"]):
        selected, _ = selector.select_tests(all_tests, [edited, *extra], False)
        if full_only.intersection(selected) != {edited}:
            raise AssertionError("only the edited full-only test should be included")
    for path in (
        ".gitmodules",
        "3rdparty/composable_kernel",
        "aiter/jit/optCompilerConfig.json",
        ".github/scripts/aiter_wheel_build.sh",
        ".github/scripts/aiter_wheel_build_deps.sh",
        "aiter/jit/core.py",
        "aiter/jit/utils/chip_info.py",
        "csrc/unknown.cu",
        "hsa/new/kernel.co",
        "gradlib/new.cpp",
        "aiter/new.py",
    ):
        selected, reason = selector.select_tests(
            all_tests, ["aiter/fused_moe.py", path], False
        )
        if reason != "fail_closed_all_p1" or set(selected) != p0 | p1:
            raise AssertionError(f"uncovered shared changes must fail closed: {path}")
    with tempfile.TemporaryDirectory() as tmp:
        fixture = Path(tmp) / "example.py"
        fixture.write_text("import aiter.ops.example as op\n", encoding="utf-8")
        if "aiter/ops/example.py" not in selector.direct_sources(fixture):
            raise AssertionError("plain import did not register the dependency")

    for source, test in (
        (
            "csrc/py_itfs_cu/asm_mla_sparse_prefill_v41.cu",
            "op_tests/test_mla_sparse_prefill_v41_asm.py",
        ),
        (
            "csrc/py_itfs_cu/asm_fmha_fwd_mxfp8.cu",
            "op_tests/test_fmha_fwd_mxfp8_asm.py",
        ),
        (
            "csrc/kernels/mla/hk_v40_decode_fwd.cu",
            "op_tests/test_mla_v40_persistent.py",
        ),
        ("hsa/gfx950/f4gemm/f4gemm_bf16_per1x32Fp4.csv", "op_tests/test_f4gemm.py"),
        (
            "aiter/configs/paged_mqa_logits_tuned.csv",
            "op_tests/test_paged_mqa_logits.py",
        ),
        ("aiter/ops/qsa.py", "tests/test_qsa_paged_kv.py"),
    ):
        selected, reason = selector.select_tests(all_tests, [source], False)
        if reason != "p0_plus_impacted_p1":
            raise AssertionError(f"expected a targeted rule for {source}")
        assert_contains(selected, test)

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
    check_workflow(selector, workflow, all_tests)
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
