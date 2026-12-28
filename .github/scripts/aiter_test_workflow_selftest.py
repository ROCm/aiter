"""Self-test label-event gating in the Aiter Test workflow."""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "aiter-test.yaml"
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


def main() -> int:
    text = WORKFLOW.read_text(encoding="utf-8")

    for job_name in ("detect_aiter_test_scope", "ci-gate"):
        assert_job_gates_non_aiter_labels(text, job_name)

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
