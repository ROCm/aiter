"""Self-test label-event gating in the Aiter Test workflow."""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "aiter-test.yaml"
WHEEL_BUILD = REPO_ROOT / ".github" / "scripts" / "aiter_wheel_build.sh"
ALLOWED_LABELS = {"run-ci", "ci:mi300x", "ci:multi-gpu"}
REJECTED_LABELS = {"ci:triton-300x", "ci:triton-355", "ci:vllm", "ci:sglang"}


def job_body(text: str, job_name: str) -> str:
    pattern = re.compile(
        rf"^  {re.escape(job_name)}:\n(.*?)(?=^  [\w-]+:\n|\Z)",
        re.MULTILINE | re.DOTALL,
    )
    match = pattern.search(text)
    if match is None:
        raise AssertionError(f"missing job {job_name!r} in {WORKFLOW}")
    return match.group(1)


def label_allowlist(body: str, job_name: str) -> set[str]:
    matches = re.findall(r"fromJSON\('(\[[^']+\])'\)", body)
    if not matches:
        raise AssertionError(f"job {job_name!r} is missing a label allowlist")
    allowlists = {tuple(json.loads(raw)) for raw in matches}
    if len(allowlists) != 1:
        raise AssertionError(
            f"job {job_name!r} has inconsistent label allowlists: {allowlists!r}"
        )
    return set(allowlists.pop())


def assert_job_gates_non_aiter_labels(text: str, job_name: str) -> None:
    body = job_body(text, job_name)
    if "github.event.action != 'labeled'" not in body:
        raise AssertionError(f"job {job_name!r} does not allow non-label events")
    labels = label_allowlist(body, job_name)
    if labels != ALLOWED_LABELS:
        raise AssertionError(
            f"job {job_name!r} label allowlist is {sorted(labels)!r}, "
            f"expected {sorted(ALLOWED_LABELS)!r}"
        )
    unexpected = labels & REJECTED_LABELS
    if unexpected:
        raise AssertionError(
            f"job {job_name!r} accepts non-Aiter labels: {sorted(unexpected)!r}"
        )


def aiter_test_job_runs(action: str, label: str = "") -> bool:
    return action != "labeled" or label in ALLOWED_LABELS


def assert_wheel_build_cache_and_deps_wiring(text: str) -> None:
    build_job = job_body(text, "build_aiter_wheels")
    if ".aiter-pip-cache" in build_job:
        raise AssertionError("pip cache must stay outside the checkout")
    restore = build_job.split("- name: Restore pip cache", 1)[1].split("- name:", 1)[0]
    save = build_job.split("- name: Save pip cache", 1)[1].split("- name:", 1)[0]
    for key_input in (
        "runner.os",
        "matrix.python_version",
        "hashFiles('requirements.txt', '.github/scripts/aiter_wheel_build_deps.sh')",
    ):
        if key_input not in restore:
            raise AssertionError(f"missing pip cache key input: {key_input}")
    if "github.run_id" in restore or "restore-keys:" in restore:
        raise AssertionError("pip cache must use a stable, exact dependency key")
    if "key: &pip_cache_key" not in restore or "key: *pip_cache_key" not in save:
        raise AssertionError("pip restore and save must share the same key")
    for guard in (
        "success()",
        "github.ref == 'refs/heads/main'",
        "github.event_name != 'pull_request'",
        "!matrix.cache_only",
        "steps.restore_pip_cache.outcome == 'success'",
        "steps.restore_pip_cache.outputs.cache-hit != 'true'",
    ):
        if guard not in save:
            raise AssertionError(f"missing pip cache save guard: {guard}")

    required = [
        "path: ${{ runner.temp }}/aiter-pip-cache",
        "PIP_CACHE_HOST_DIR: ${{ runner.temp }}/aiter-pip-cache",
        'mkdir -p "${PIP_CACHE_HOST_DIR}"',
        '-v "${PIP_CACHE_HOST_DIR}:/root/.cache/pip"',
        "chown -R root:root /root/.cache/pip",
        'rm -f "${WORKSPACE}/.aiter-build-deps-ready"',
        "touch .aiter-build-deps-ready",
        "if [ -f .aiter-build-deps-ready ]; then",
        '-e AITER_CI_SKIP_BUILD_DEPS="${skip_build_deps}"',
        "chmod -R a+rwX /root/.cache/pip",
        "AITER_SCCACHE_CONFIG_ONLY=1 . .github/scripts/aiter_sccache_env.sh",
    ]
    missing = [needle for needle in required if needle not in build_job]
    if missing:
        raise AssertionError(
            "build_aiter_wheels is missing cache/deps wiring: " + ", ".join(missing)
        )
    if "-e AITER_USE_SCCACHE=0" in build_job:
        raise AssertionError("Record build inputs must not force sccache off")

    script = WHEEL_BUILD.read_text(encoding="utf-8")
    script_required = [
        "AITER_CI_SKIP_BUILD_DEPS",
        'if [ "${AITER_CI_SKIP_BUILD_DEPS:-0}" = 1 ]; then',
        "Skipping build dependency install",
        "bash .github/scripts/aiter_wheel_build_deps.sh",
    ]
    missing = [needle for needle in script_required if needle not in script]
    if missing:
        raise AssertionError(
            "aiter_wheel_build.sh is missing skip-deps behavior: " + ", ".join(missing)
        )


def assert_flydsl_snapshot_policy(text: str) -> None:
    standard = job_body(text, "standard")
    producer = "github.event_name == 'schedule' && github.ref == 'refs/heads/main'"
    guards = {
        "Pack FlyDSL snapshot": producer,
        "Publish FlyDSL snapshot": producer
        + " && steps.flydsl_pack.outcome == 'success'",
        "Download FlyDSL snapshot": "github.event_name == 'pull_request' && env.FLYDSL_RUN != ''",
    }
    for name, expected in guards.items():
        step = standard.split(f"- name: {name}\n", 1)[1].split("- name:", 1)[0]
        guard = step.split("if:", 1)[1].split("continue-on-error:", 1)[0]
        if " ".join(guard.replace(">-", "").split()) != expected:
            raise AssertionError(f"unexpected {name} guard: {guard.strip()}")
    if "pattern: flydsl-v1-${{ matrix.label }}-*" not in standard:
        raise AssertionError("restore must include all FlyDSL shards for this GPU")


def main() -> int:
    text = WORKFLOW.read_text(encoding="utf-8")

    for job_name in ("detect_aiter_test_scope", "ci-gate"):
        assert_job_gates_non_aiter_labels(text, job_name)
    assert_wheel_build_cache_and_deps_wiring(text)
    assert_flydsl_snapshot_policy(text)

    expected = {
        ("opened", ""): True,
        ("synchronize", ""): True,
        ("labeled", "run-ci"): True,
        ("labeled", "ci:mi300x"): True,
        ("labeled", "ci:multi-gpu"): True,
        ("labeled", "ci:triton-300x"): False,
        ("labeled", "ci:triton-355"): False,
        ("labeled", "ci:vllm"): False,
    }
    for (action, label), should_run in expected.items():
        actual = aiter_test_job_runs(action, label)
        if actual != should_run:
            raise AssertionError(
                f"Aiter Test label gate returned {actual!r} for "
                f"action={action!r} label={label!r}; expected {should_run!r}"
            )
        print(f"action={action or '<none>'} label={label or '<none>'}: {actual}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
