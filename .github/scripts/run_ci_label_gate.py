#!/usr/bin/env python3
"""Authorize heavy CI from a run-ci label and trusted approval status."""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

RUN_CI_LABEL = "run-ci"
APPROVAL_CONTEXT = "ci/aiter-run-ci-approved"
APPROVAL_CREATOR = "github-actions[bot]"
MAX_PAGES = 30


class APIError(RuntimeError):
    pass


@dataclass(frozen=True)
class LabelGateResult:
    authorized: bool
    reason: str
    actor: str = ""


class GitHub:
    def __init__(self, repo: str, token: str):
        self.repo = repo
        self.token = token

    def request(self, path: str) -> Any:
        url = (
            path
            if path.startswith("https://")
            else f"https://api.github.com/repos/{self.repo}/{path.lstrip('/')}"
        )
        req = urllib.request.Request(url)
        req.add_header("Accept", "application/vnd.github+json")
        req.add_header("X-GitHub-Api-Version", "2022-11-28")
        req.add_header("User-Agent", "aiter-run-ci-label-gate")
        if self.token:
            req.add_header("Authorization", f"Bearer {self.token}")
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                raw = response.read()
                return json.loads(raw or b"null")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:500]
            raise APIError(f"GET {url}: HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise APIError(f"GET {url}: {exc}") from exc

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


def event_time(event: dict[str, Any]) -> tuple[str, int]:
    created = event.get("created_at") or ""
    event_id = event.get("id")
    return created, int(event_id or 0)


def latest_active_label_event(
    events: list[dict[str, Any]], label_name: str
) -> dict[str, Any] | None:
    active_event = None
    for event in sorted(events, key=event_time):
        if event.get("event") not in {"labeled", "unlabeled"}:
            continue
        if ((event.get("label") or {}).get("name")) != label_name:
            continue
        if event["event"] == "labeled":
            active_event = event
        else:
            active_event = None
    return active_event


def status_time(status: dict[str, Any]) -> tuple[str, int]:
    created = status.get("created_at") or ""
    status_id = status.get("id")
    return created, int(status_id or 0)


def status_creator(status: dict[str, Any]) -> str:
    return ((status.get("creator") or {}).get("login")) or ""


def latest_context_status(
    statuses: list[dict[str, Any]], context: str
) -> dict[str, Any] | None:
    matches = [status for status in statuses if status.get("context") == context]
    return max(matches, key=status_time) if matches else None


def evaluate_run_ci_label(
    api: GitHub,
    pr_number: int,
    head_sha: str,
    label_name: str = RUN_CI_LABEL,
    approval_context: str = APPROVAL_CONTEXT,
    approval_creator: str = APPROVAL_CREATOR,
) -> LabelGateResult:
    timeline = api.pages(f"issues/{pr_number}/timeline")
    label_event = latest_active_label_event(timeline, label_name)
    if label_event is None:
        return LabelGateResult(False, "missing-run-ci-label")

    actor = ((label_event.get("actor") or {}).get("login")) or ""
    status = latest_context_status(
        api.pages(f"commits/{head_sha}/statuses"),
        approval_context,
    )
    if status is None:
        return LabelGateResult(False, "missing-run-ci-approval-status", actor)
    if status_creator(status) != approval_creator:
        return LabelGateResult(False, "run-ci-approval-status-wrong-creator", actor)
    if (status.get("created_at") or "") < event_time(label_event)[0]:
        return LabelGateResult(False, "run-ci-approval-before-label", actor)
    if status.get("state") != "success":
        return LabelGateResult(False, "run-ci-approval-status-not-success", actor)

    return LabelGateResult(True, "authorized-run-ci-label", actor)


def print_outputs(result: LabelGateResult) -> None:
    print(f"authorized={'true' if result.authorized else 'false'}")
    print(f"reason={result.reason}")
    print(f"actor={result.actor}")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--pr", type=int, required=True)
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--label", default=RUN_CI_LABEL)
    parser.add_argument("--approval-context", default=APPROVAL_CONTEXT)
    parser.add_argument(
        "--approval-creator",
        default=os.environ.get("CI_GATE_APPROVAL_CREATOR", APPROVAL_CREATOR),
    )
    parser.add_argument("--team-slug", default="", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN", "")
    result = evaluate_run_ci_label(
        GitHub(args.repo, token),
        args.pr,
        args.head_sha,
        args.label,
        args.approval_context,
        args.approval_creator,
    )
    print_outputs(result)
    return 0 if result.authorized else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
