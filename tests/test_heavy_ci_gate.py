import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GATE_SCRIPT = REPO_ROOT / ".github" / "scripts" / "check_heavy_ci_gate.sh"
HEAD_SHA = "abc123"
OLD_SHA = "def456"


def _review(state, *, author="reviewer", commit_id=HEAD_SHA):
    return {
        "state": state,
        "author": author,
        "commit_id": commit_id,
        "submitted_at": "2026-12-01T00:00:00Z",
        "id": 1,
    }


# `gh` is faked below, `jq` is not: the gate parses the event JSON with it. A
# GitHub runner ships jq, which is also the only place this script runs for
# real, so skipping here costs nothing there. Worth knowing that it costs
# everything on a box without jq -- these become silently unrun rather than red.
pytestmark = pytest.mark.skipif(
    shutil.which("jq") is None, reason="the CI gate script parses its event with jq"
)


def _run_gate(
    tmp_path,
    *,
    event_name="pull_request",
    action=None,
    event_label=None,
    labels=(),
    run_ci_actor=None,
    run_ci_after_head=True,
    app_approved=True,
    draft=False,
    base_ref="main",
    changed_files=("aiter/ops/triton/kernel.py",),
    live_head_sha=HEAD_SHA,
    event_head_sha=HEAD_SHA,
    pr_author="author",
    existing_run=False,
    existing_job_conclusion="success",
    existing_job_status="completed",
):
    event_path = tmp_path / "event.json"
    output_path = tmp_path / "output.txt"
    summary_path = tmp_path / "summary.md"
    if action is None:
        action = "submitted" if event_name == "pull_request_review" else "synchronize"
    payload = {"action": action}
    if event_name in {"pull_request", "pull_request_target", "pull_request_review"}:
        payload["pull_request"] = {
            "number": 2166,
            "draft": draft,
            "base": {"ref": base_ref},
            "head": {"sha": event_head_sha, "ref": "feature-branch"},
            "user": {"login": pr_author},
            "labels": [{"name": label} for label in labels],
        }
    if event_name == "pull_request_review":
        payload["review"] = {"state": "approved"}
    if action == "labeled":
        payload["label"] = {"name": event_label or "run-ci"}
    event_path.write_text(json.dumps(payload), encoding="utf-8")

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_gh = fake_bin / "gh"
    fake_gh.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
if [[ " $* " == *"/pulls/"*"/files"* ]]; then
  printf '%s\\n' "${FAKE_CHANGED_FILES:-aiter/ops/triton/kernel.py}"
elif [[ " $* " == *"/issues/"*"/timeline"* ]]; then
  printf '%s\\n' "${FAKE_TIMELINE_JSONL:-}"
elif [[ " $* " == *"/pulls/"* ]]; then
  printf '%s\\t%s\\n' "${FAKE_LIVE_HEAD_SHA:-abc123}" "${FAKE_PR_AUTHOR:-author}"
elif [[ " $* " == *"/actions/runs/123/jobs"* ]]; then
  printf '%s\\n' "${FAKE_EXISTING_JOBS_JSONL:-}"
elif [[ " $* " == *"/actions/runs"* ]]; then
  printf '%s\\n' "${FAKE_EXISTING_RUNS_JSONL:-}"
elif [[ " $* " == *" /labels "* ]]; then
  exit 0
else
  echo "unexpected gh invocation: $*" >&2
  exit 2
fi
""",
        encoding="utf-8",
    )
    fake_gh.chmod(0o755)

    timeline = []
    if run_ci_actor:
        timeline.append(
            {
                "id": 1,
                "event": "head_ref_force_pushed",
                "commit_id": live_head_sha,
                "created_at": "2026-12-01T00:00:01Z",
            }
        )
        timeline.append(
            {
                "id": 2,
                "event": "labeled",
                "label": {"name": "run-ci"},
                "actor": {"login": run_ci_actor},
                "created_at": (
                    "2026-12-01T00:00:02Z"
                    if run_ci_after_head
                    else "2026-12-01T00:00:00Z"
                ),
            }
        )
    if run_ci_actor is None:
        label_result = "authorized=false\nreason=missing-run-ci-label\nactor="
    elif not app_approved:
        label_result = (
            "authorized=false\n"
            "reason=missing-run-ci-approval-status\n"
            f"actor={run_ci_actor}"
        )
    else:
        label_result = (
            "authorized=true\n"
            "reason=authorized-run-ci-label\n"
            f"actor={run_ci_actor}"
        )
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{fake_bin}:{env['PATH']}",
            "GITHUB_OUTPUT": str(output_path),
            "GITHUB_STEP_SUMMARY": str(summary_path),
            "GITHUB_EVENT_NAME": event_name,
            "GITHUB_EVENT_PATH": str(event_path),
            "GITHUB_REPOSITORY": "ROCm/aiter",
            "GITHUB_RUN_ID": "456",
            "GITHUB_WORKFLOW": "Aiter Test",
            "CI_GATE_PATHS_IGNORE": "docs/**",
            "CI_GATE_DUPLICATE_JOB_PATTERNS": "build_aiter_wheels\nStandard Tests (1 GPU)",
            "FAKE_CHANGED_FILES": "\n".join(changed_files),
            "FAKE_TIMELINE_JSONL": "\n".join(json.dumps(event) for event in timeline),
            "CI_GATE_RUN_CI_LABEL_RESULT": label_result,
            "FAKE_LIVE_HEAD_SHA": live_head_sha,
            "FAKE_PR_AUTHOR": pr_author,
            "FAKE_EXISTING_RUNS_JSONL": (
                json.dumps(
                    {
                        "id": 123,
                        "name": "Aiter Test",
                        "event": "pull_request",
                        "status": "in_progress",
                        "conclusion": None,
                    }
                )
                if existing_run
                else ""
            ),
            "FAKE_EXISTING_JOBS_JSONL": (
                json.dumps(
                    {
                        "name": "build_aiter_wheels",
                        "status": existing_job_status,
                        "conclusion": existing_job_conclusion,
                    }
                )
                if existing_run
                else ""
            ),
        }
    )
    subprocess.run(["bash", str(GATE_SCRIPT)], check=True, env=env)
    return dict(
        line.split("=", 1)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    )


def test_ci_label_does_not_authorize_without_run_ci(tmp_path):
    result = _run_gate(tmp_path, labels=("ci:all",))

    assert result["should_run"] == "false"
    assert result["reason"] == "missing-run-ci-label"


def test_team_aiter_run_ci_label_authorizes(tmp_path):
    result = _run_gate(tmp_path, run_ci_actor="maintainer")

    assert result["should_run"] == "true"
    assert result["reason"] == "authorized-run-ci-label"
    assert result["gate_decision"] == "RUN_CI_AUTHORIZED"
    assert result["authorization_count"] == "1"
    assert result["review_decision"] == "RUN_CI_AUTHORIZED"
    assert result["approval_count"] == "1"


def test_run_ci_label_without_app_approval_does_not_authorize(tmp_path):
    result = _run_gate(tmp_path, run_ci_actor="contributor", app_approved=False)

    assert result["should_run"] == "false"
    assert result["reason"] == "missing-run-ci-approval-status"


def test_older_run_ci_label_can_authorize_current_head_with_app_approval(tmp_path):
    result = _run_gate(tmp_path, run_ci_actor="maintainer", run_ci_after_head=False)

    assert result["should_run"] == "true"
    assert result["reason"] == "authorized-run-ci-label"


def test_run_ci_label_skips_when_heavy_ci_already_exists(tmp_path):
    result = _run_gate(
        tmp_path,
        run_ci_actor="maintainer",
        existing_run=True,
    )

    assert result["should_run"] == "false"
    assert result["reason"] == "existing-heavy-ci-run"


def test_run_ci_label_runs_when_existing_heavy_ci_was_skipped(tmp_path):
    result = _run_gate(
        tmp_path,
        run_ci_actor="maintainer",
        existing_run=True,
        existing_job_conclusion="skipped",
    )

    assert result["should_run"] == "true"
    assert result["reason"] == "authorized-run-ci-label"


def test_run_ci_label_runs_when_existing_heavy_ci_failed(tmp_path):
    result = _run_gate(
        tmp_path,
        run_ci_actor="maintainer",
        existing_run=True,
        existing_job_conclusion="failure",
    )

    assert result["should_run"] == "true"
    assert result["reason"] == "authorized-run-ci-label"


def test_ci_label_event_does_not_dedup_against_existing_heavy_ci(tmp_path):
    result = _run_gate(
        tmp_path,
        action="labeled",
        event_label="ci:mi300x",
        labels=("run-ci", "ci:mi300x"),
        run_ci_actor="maintainer",
        existing_run=True,
    )

    assert result["should_run"] == "true"
    assert result["reason"] == "authorized-run-ci-label"


def test_draft_pr_does_not_run(tmp_path):
    result = _run_gate(tmp_path, draft=True, run_ci_actor="maintainer")

    assert result["should_run"] == "false"
    assert result["reason"] == "draft-pull-request"


def test_ignored_paths_only_does_not_run(tmp_path):
    result = _run_gate(tmp_path, changed_files=("docs/ci.md",))

    assert result["should_run"] == "false"
    assert result["reason"] == "ignored-paths-only"


def test_non_main_base_branch_does_not_run(tmp_path):
    result = _run_gate(tmp_path, base_ref="release/1.0")

    assert result["should_run"] == "false"
    assert result["reason"] == "non-main-base-branch"


def test_non_pr_event_keeps_existing_behavior(tmp_path):
    result = _run_gate(tmp_path, event_name="push")

    assert result["should_run"] == "true"
    assert result["reason"] == "non-pull-request-event"


def test_pull_request_review_event_does_not_run(tmp_path):
    result = _run_gate(tmp_path, event_name="pull_request_review")

    assert result["should_run"] == "false"
    assert result["reason"] == "review-event-disabled"


def test_stale_event_head_does_not_run(tmp_path):
    result = _run_gate(
        tmp_path,
        event_head_sha=OLD_SHA,
        live_head_sha=HEAD_SHA,
        run_ci_actor="maintainer",
    )

    assert result["should_run"] == "false"
    assert result["reason"] == "stale-head"
