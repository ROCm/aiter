#!/usr/bin/env python3
"""Write the aggregate Aiter heavy CI commit status.

The required branch rule should use the commit status context
``Aiter Heavy CI Status`` instead of an Actions job that may be skipped.
This script runs from trusted default-branch workflow code and reads GitHub
metadata only; it never checks out or executes pull request code.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from typing import Any

CONTEXT = "Aiter Heavy CI Status"
AITER_TEST_WORKFLOW = "Aiter Test"
AITER_TEST_GATE_JOB = "Aiter Test Gate"
TRITON_TEST_WORKFLOW = "Triton Test"
TRITON_TEST_RESULT_JOB = "Triton Test Results"
HEAVY_SUCCESS_JOB_NAMES = {"Standard Test Results"}
HEAVY_SUCCESS_JOB_PREFIXES = (
    "build_aiter_wheels",
    "Standard Tests (1 GPU)",
    "Multi-GPU Tests (8 GPU)",
)
TRITON_LABELS = {"ci:triton-300x", "ci:triton-355"}
TRITON_PATH_PREFIXES = (
    "aiter/ops/triton/",
    "op_tests/triton_tests/",
    "op_tests/op_benchmarks/triton/",
)
TRITON_PATHS = {
    ".github/requirements/triton-test.txt",
    ".github/scripts/build_aiter_triton.sh",
    ".github/scripts/download_triton_wheel.sh",
    ".github/scripts/install_triton.sh",
    ".github/scripts/select_triton_tests.py",
    ".github/scripts/split_tests.sh",
    ".github/scripts/verify_triton_pin.py",
    ".github/workflows/prepare-triton-wheel.yaml",
    ".github/workflows/triton-test.yaml",
}
PR_EVENTS = {"pull_request", "pull_request_review"}
BLOCKED_REVIEW_STATES = {"CHANGES_REQUESTED", "REVIEW_REQUIRED"}
MAX_PAGES = 30


class APIError(RuntimeError):
    pass


class GitHub:
    def __init__(self, repo: str, token: str):
        self.repo = repo
        self.token = token

    def request(self, path: str, method: str = "GET", body: Any = None) -> Any:
        url = (
            path
            if path.startswith("https://")
            else f"https://api.github.com/repos/{self.repo}/{path.lstrip('/')}"
        )
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Accept", "application/vnd.github+json")
        req.add_header("X-GitHub-Api-Version", "2022-11-28")
        req.add_header("User-Agent", "aiter-heavy-ci-status")
        if self.token:
            req.add_header("Authorization", f"Bearer {self.token}")
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                raw = response.read()
                return json.loads(raw or b"null")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:500]
            raise APIError(f"{method} {url}: HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise APIError(f"{method} {url}: {exc}") from exc

    def pages(self, path: str) -> list[Any]:
        values: list[Any] = []
        separator = "&" if "?" in path else "?"
        for page in range(1, MAX_PAGES + 1):
            batch = self.request(f"{path}{separator}per_page=100&page={page}")
            if not isinstance(batch, list):
                raise APIError(f"expected list from {path}")
            values.extend(batch)
            if len(batch) < 100:
                return values
        return values


def aiter_ignored_path(path: str) -> bool:
    return (
        path.endswith(".md")
        or path.startswith(
            ("docs/", ".github/workflows/", ".claude/", "op_tests/windows/")
        )
        or path in {"LICENSE", ".gitignore", ".github/actionlint.yaml"}
        or path
        in {
            ".github/scripts/aiter_revert_fast.py",
            ".github/scripts/sglang_downstream.py",
        }
    )


def aiter_tests_required(pr: dict[str, Any], paths: list[str]) -> tuple[bool, str]:
    head_ref = ((pr.get("head") or {}).get("ref")) or ""
    title = (pr.get("title") or "").lower()
    if head_ref.startswith("aiter-bot/revert-") or "[bot revert]" in title:
        return False, "bot-revert-fast-workflow"
    if pr.get("draft"):
        return False, "draft-pull-request"

    labels = {
        (label.get("name") or "")
        for label in (pr.get("labels") or [])
        if isinstance(label, dict)
    }
    if {"ci:mi300x", "ci:multi-gpu"} & labels:
        return True, "ci-label"

    if not paths:
        return True, "unknown-changed-files"
    for path in paths:
        if path == ".github/workflows/aiter-test.yaml" or not aiter_ignored_path(path):
            return True, "matching-changed-files"
    return False, "ignored-paths-only"


def triton_tests_required(pr: dict[str, Any], paths: list[str]) -> tuple[bool, str]:
    if pr.get("draft"):
        return False, "draft-pull-request"

    labels = {
        (label.get("name") or "")
        for label in (pr.get("labels") or [])
        if isinstance(label, dict)
    }
    if TRITON_LABELS & labels:
        return True, "ci-label"

    if not paths:
        return True, "unknown-changed-files"
    for path in paths:
        if path in TRITON_PATHS or path.startswith(TRITON_PATH_PREFIXES):
            return True, "matching-changed-files"
    return False, "no-triton-changes"


def current_review_decision(
    api: GitHub, number: int, head_sha: str, author: str
) -> str:
    latest_terminal_state: dict[str, str] = {}
    for review in api.pages(f"pulls/{number}/reviews"):
        if review.get("commit_id") != head_sha:
            continue
        state = (review.get("state") or "").upper()
        if state not in {"APPROVED", "CHANGES_REQUESTED", "DISMISSED"}:
            continue
        login = ((review.get("user") or {}).get("login")) or ""
        if login:
            latest_terminal_state[login] = state

    approvals = [
        login
        for login, state in latest_terminal_state.items()
        if state == "APPROVED" and login != author
    ]
    changes_requested = [
        login
        for login, state in latest_terminal_state.items()
        if state == "CHANGES_REQUESTED" and login != author
    ]
    if changes_requested:
        return "CHANGES_REQUESTED"
    if approvals:
        return "APPROVED"
    return "REVIEW_REQUIRED"


def action_run_jobs(api: GitHub, run_id: int) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for page in range(1, MAX_PAGES + 1):
        result = api.request(f"actions/runs/{run_id}/jobs?per_page=100&page={page}")
        batch = result.get("jobs") if isinstance(result, dict) else []
        jobs.extend(batch or [])
        if len(batch or []) < 100:
            break
    return jobs


def workflow_runs(
    api: GitHub, head_sha: str, workflow_name: str
) -> list[dict[str, Any]]:
    result = api.request(f"actions/runs?head_sha={head_sha}&per_page=100")
    runs = result.get("workflow_runs") if isinstance(result, dict) else []
    selected = [
        run
        for run in runs or []
        if run.get("name") == workflow_name and run.get("event") in PR_EVENTS
    ]
    return sorted(
        selected,
        key=lambda run: run.get("created_at") or run.get("run_started_at") or "",
        reverse=True,
    )


def aiter_test_runs(api: GitHub, head_sha: str) -> list[dict[str, Any]]:
    return workflow_runs(api, head_sha, AITER_TEST_WORKFLOW)


def triton_test_runs(api: GitHub, head_sha: str) -> list[dict[str, Any]]:
    return workflow_runs(api, head_sha, TRITON_TEST_WORKFLOW)


def has_successful_heavy_job(jobs: list[dict[str, Any]]) -> bool:
    for job in jobs:
        if job.get("status") != "completed" or job.get("conclusion") != "success":
            continue
        name = job.get("name") or ""
        if name in HEAVY_SUCCESS_JOB_NAMES or name.startswith(
            HEAVY_SUCCESS_JOB_PREFIXES
        ):
            return True
    return False


def evaluate_workflow_result(
    api: GitHub,
    runs: list[dict[str, Any]],
    pr_url: str,
    result_job_name: str,
    running_description: str,
    passed_description: str,
    failed_prefix: str,
    missing_result_description: str,
    success_predicate: Any | None = None,
    ignore_missing_result_jobs: bool = False,
) -> tuple[str, str, str]:
    cancelled_url = ""
    for run in runs:
        run_url = run.get("html_url") or pr_url
        jobs = action_run_jobs(api, int(run["id"]))
        result_jobs = [job for job in jobs if job.get("name") == result_job_name]
        if run.get("status") in {"queued", "in_progress", "waiting", "requested"}:
            return "pending", running_description, run_url

        if not result_jobs and ignore_missing_result_jobs:
            continue

        if not result_jobs:
            continue

        for job in result_jobs:
            if job.get("status") != "completed":
                return "pending", running_description, run_url
            conclusion = job.get("conclusion")
            if conclusion == "success":
                if success_predicate is None or success_predicate(jobs):
                    return "success", passed_description, run_url
                continue
            if conclusion == "cancelled":
                cancelled_url = cancelled_url or run_url
                continue
            if conclusion in {"failure", "timed_out", "action_required"}:
                return "failure", f"{failed_prefix}: {conclusion}", run_url

    if cancelled_url:
        return "failure", f"{failed_prefix}: cancelled", cancelled_url
    return "pending", missing_result_description, pr_url


def evaluate_aiter_runs(
    api: GitHub, head_sha: str, pr_url: str
) -> tuple[str, str, str]:
    return evaluate_workflow_result(
        api=api,
        runs=aiter_test_runs(api, head_sha),
        pr_url=pr_url,
        result_job_name=AITER_TEST_GATE_JOB,
        running_description="Aiter heavy CI is running",
        passed_description="Aiter heavy CI passed",
        failed_prefix="Aiter heavy CI failed",
        missing_result_description="Waiting for Aiter heavy CI run",
        success_predicate=has_successful_heavy_job,
    )


def evaluate_triton_runs(
    api: GitHub, head_sha: str, pr_url: str
) -> tuple[str, str, str]:
    return evaluate_workflow_result(
        api=api,
        runs=triton_test_runs(api, head_sha),
        pr_url=pr_url,
        result_job_name=TRITON_TEST_RESULT_JOB,
        running_description="Triton CI is running",
        passed_description="Triton CI passed",
        failed_prefix="Triton CI failed",
        missing_result_description="Waiting for Triton CI run",
        ignore_missing_result_jobs=True,
    )


def evaluate_status(api: GitHub, number: int) -> tuple[str, str, str, str]:
    pr = api.request(f"pulls/{number}")
    files = api.pages(f"pulls/{number}/files")
    paths = [item.get("filename") or "" for item in files]
    head_sha = ((pr.get("head") or {}).get("sha")) or ""
    pr_url = pr.get("html_url") or ""
    author = ((pr.get("user") or {}).get("login")) or ""

    if not head_sha:
        raise APIError("PR head SHA is missing")

    aiter_required, aiter_reason = aiter_tests_required(pr, paths)
    triton_required, triton_reason = triton_tests_required(pr, paths)
    if not aiter_required and not triton_required:
        return (
            "success",
            f"Aiter heavy CI not required: {aiter_reason}; {triton_reason}",
            pr_url,
            head_sha,
        )

    decision = current_review_decision(api, number, head_sha, author)
    if decision in BLOCKED_REVIEW_STATES:
        return (
            "pending",
            f"Waiting for non-author approval ({decision.lower()})",
            pr_url,
            head_sha,
        )

    target_url = pr_url
    if aiter_required:
        state, description, target_url = evaluate_aiter_runs(api, head_sha, pr_url)
        if state != "success":
            return state, description, target_url, head_sha

    if triton_required:
        state, description, target_url = evaluate_triton_runs(api, head_sha, pr_url)
        if state != "success":
            return state, description, target_url, head_sha

    if aiter_required and triton_required:
        return "success", "Aiter and Triton heavy CI passed", target_url, head_sha
    if triton_required:
        return "success", "Triton CI passed", target_url, head_sha
    return "success", "Aiter heavy CI passed", target_url, head_sha


def resolve_pr_number(api: GitHub, env: Mapping[str, str]) -> int | None:
    raw = env.get("PR_NUMBER", "").strip()
    if raw:
        return int(raw)

    head_sha = env.get("WORKFLOW_HEAD_SHA", "").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", head_sha):
        return None
    query = urllib.parse.urlencode(
        {"q": f"repo:{api.repo} is:pr is:open {head_sha}", "per_page": 100}
    )
    found = api.request(f"https://api.github.com/search/issues?{query}")
    items = found.get("items") if isinstance(found, dict) else []
    if len(items or []) != 1:
        return None
    return int(items[0]["number"])


def post_status(
    api: GitHub, sha: str, state: str, description: str, target_url: str
) -> None:
    statuses = api.request(f"commits/{sha}/statuses?per_page=100")
    description = description[:140]
    existing = next(
        (
            status
            for status in statuses
            if status.get("context") == CONTEXT
            and status.get("state") == state
            and status.get("description") == description
            and status.get("target_url") == target_url
        ),
        None,
    )
    if existing:
        return
    api.request(
        f"statuses/{sha}",
        method="POST",
        body={
            "state": state,
            "context": CONTEXT,
            "description": description,
            "target_url": target_url,
        },
    )


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("pr", nargs="?", help="pull request number")
    args = parser.parse_args(argv)

    repo = os.environ.get("GITHUB_REPOSITORY", "ROCm/aiter")
    api = GitHub(repo, os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN", ""))
    number = int(args.pr) if args.pr else resolve_pr_number(api, os.environ)
    if number is None:
        print("No open pull request matched this event.")
        return 0

    state, description, target_url, head_sha = evaluate_status(api, number)
    print(f"{CONTEXT}: {state} - {description}")
    post_status(api, head_sha, state, description, target_url)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
