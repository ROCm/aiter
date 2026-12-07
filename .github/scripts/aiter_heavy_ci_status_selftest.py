#!/usr/bin/env python3
"""Regression tests for aiter_heavy_ci_status.py."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from typing import Any

SCRIPT = Path(__file__).with_name("aiter_heavy_ci_status.py")
SPEC = importlib.util.spec_from_file_location("aiter_heavy_ci_status", SCRIPT)
assert SPEC and SPEC.loader
status = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = status
SPEC.loader.exec_module(status)


class RequestAPI:
    repo = "ROCm/aiter"

    def __init__(self, responses: dict[str, Any]):
        self.responses = responses
        self.requests: list[tuple[str, str, Any]] = []

    def request(self, path: str, method: str = "GET", body: Any = None) -> Any:
        self.requests.append((path, method, body))
        response = self.responses.get(path)
        if isinstance(response, Exception):
            raise response
        return response

    def pages(self, path: str) -> list[Any]:
        return self.responses.get(path, [])


def pull(head: str = "head0000000", **extra: Any) -> dict[str, Any]:
    value = {
        "head": {"sha": head, "ref": "feature"},
        "html_url": "https://example/pr",
        "draft": False,
        "title": "kernel",
        "user": {"login": "alice"},
        "labels": [],
    }
    value.update(extra)
    return value


class AiterHeavyCiStatusSelftest(unittest.TestCase):
    def test_success_when_not_required(self) -> None:
        api = RequestAPI(
            {
                "pulls/1": pull(title="docs"),
                "pulls/1/files": [{"filename": "docs/gate.md"}],
            }
        )
        state, description, _, _ = status.evaluate_status(api, 1)
        self.assertEqual(state, "success")
        self.assertIn("not required", description)

    def test_pending_until_non_author_approval(self) -> None:
        api = RequestAPI(
            {
                "pulls/2": pull(),
                "pulls/2/files": [{"filename": "aiter/ops/matmul.py"}],
                "pulls/2/reviews": [],
            }
        )
        state, description, _, _ = status.evaluate_status(api, 2)
        self.assertEqual(state, "pending")
        self.assertIn("approval", description)

    def test_self_approval_does_not_authorize(self) -> None:
        api = RequestAPI(
            {
                "pulls/3": pull(),
                "pulls/3/files": [{"filename": "aiter/ops/matmul.py"}],
                "pulls/3/reviews": [
                    {
                        "commit_id": "head0000000",
                        "state": "APPROVED",
                        "user": {"login": "alice"},
                    }
                ],
            }
        )
        state, description, _, _ = status.evaluate_status(api, 3)
        self.assertEqual(state, "pending")
        self.assertIn("approval", description)

    def test_pending_while_aiter_test_run_is_active(self) -> None:
        api = RequestAPI(
            {
                "pulls/4": pull(),
                "pulls/4/files": [{"filename": "aiter/ops/matmul.py"}],
                "pulls/4/reviews": [
                    {
                        "commit_id": "head0000000",
                        "state": "APPROVED",
                        "user": {"login": "bob"},
                    }
                ],
                "actions/runs?head_sha=head0000000&per_page=100": {
                    "workflow_runs": [
                        {
                            "id": 101,
                            "name": "Aiter Test",
                            "event": "pull_request_review",
                            "status": "in_progress",
                            "html_url": "https://example/run/101",
                            "created_at": "2026-01-01T00:00:00Z",
                        }
                    ]
                },
                "actions/runs/101/jobs?per_page=100&page=1": {"jobs": []},
            }
        )
        state, description, target_url, _ = status.evaluate_status(api, 4)
        self.assertEqual(state, "pending")
        self.assertIn("running", description)
        self.assertEqual(target_url, "https://example/run/101")

    def test_running_duplicate_run_overrides_older_cancelled_run(self) -> None:
        api = RequestAPI(
            {
                "pulls/6": pull(),
                "pulls/6/files": [{"filename": "aiter/ops/matmul.py"}],
                "pulls/6/reviews": [
                    {
                        "commit_id": "head0000000",
                        "state": "APPROVED",
                        "user": {"login": "bob"},
                    }
                ],
                "actions/runs?head_sha=head0000000&per_page=100": {
                    "workflow_runs": [
                        {
                            "id": 201,
                            "name": "Aiter Test",
                            "event": "pull_request",
                            "status": "completed",
                            "html_url": "https://example/run/201",
                            "created_at": "2026-01-01T00:00:01Z",
                        },
                        {
                            "id": 202,
                            "name": "Aiter Test",
                            "event": "pull_request",
                            "status": "in_progress",
                            "html_url": "https://example/run/202",
                            "created_at": "2026-01-01T00:00:02Z",
                        },
                    ]
                },
                "actions/runs/201/jobs?per_page=100&page=1": {
                    "jobs": [
                        {
                            "name": "Aiter Test Gate",
                            "status": "completed",
                            "conclusion": "cancelled",
                        }
                    ]
                },
                "actions/runs/202/jobs?per_page=100&page=1": {"jobs": []},
            }
        )
        state, description, target_url, _ = status.evaluate_status(api, 6)
        self.assertEqual(state, "pending")
        self.assertIn("running", description)
        self.assertEqual(target_url, "https://example/run/202")

    def test_successful_sibling_run_overrides_duplicate_cancelled_run(self) -> None:
        api = RequestAPI(
            {
                "pulls/7": pull(),
                "pulls/7/files": [{"filename": "aiter/ops/matmul.py"}],
                "pulls/7/reviews": [
                    {
                        "commit_id": "head0000000",
                        "state": "APPROVED",
                        "user": {"login": "bob"},
                    }
                ],
                "actions/runs?head_sha=head0000000&per_page=100": {
                    "workflow_runs": [
                        {
                            "id": 301,
                            "name": "Aiter Test",
                            "event": "pull_request",
                            "status": "completed",
                            "html_url": "https://example/run/301",
                            "created_at": "2026-01-01T00:00:02Z",
                        },
                        {
                            "id": 302,
                            "name": "Aiter Test",
                            "event": "pull_request",
                            "status": "completed",
                            "html_url": "https://example/run/302",
                            "created_at": "2026-01-01T00:00:01Z",
                        },
                    ]
                },
                "actions/runs/301/jobs?per_page=100&page=1": {
                    "jobs": [
                        {
                            "name": "Aiter Test Gate",
                            "status": "completed",
                            "conclusion": "cancelled",
                        }
                    ]
                },
                "actions/runs/302/jobs?per_page=100&page=1": {
                    "jobs": [
                        {
                            "name": "Aiter Test Gate",
                            "status": "completed",
                            "conclusion": "success",
                        },
                        {
                            "name": "Standard Test Results",
                            "status": "completed",
                            "conclusion": "success",
                        },
                    ]
                },
            }
        )
        state, description, target_url, _ = status.evaluate_status(api, 7)
        self.assertEqual(state, "success")
        self.assertIn("passed", description)
        self.assertEqual(target_url, "https://example/run/302")

    def test_cancelled_gate_fails_when_no_other_run_can_authorize(self) -> None:
        api = RequestAPI(
            {
                "pulls/8": pull(),
                "pulls/8/files": [{"filename": "aiter/ops/matmul.py"}],
                "pulls/8/reviews": [
                    {
                        "commit_id": "head0000000",
                        "state": "APPROVED",
                        "user": {"login": "bob"},
                    }
                ],
                "actions/runs?head_sha=head0000000&per_page=100": {
                    "workflow_runs": [
                        {
                            "id": 401,
                            "name": "Aiter Test",
                            "event": "pull_request",
                            "status": "completed",
                            "html_url": "https://example/run/401",
                            "created_at": "2026-01-01T00:00:01Z",
                        }
                    ]
                },
                "actions/runs/401/jobs?per_page=100&page=1": {
                    "jobs": [
                        {
                            "name": "Aiter Test Gate",
                            "status": "completed",
                            "conclusion": "cancelled",
                        }
                    ]
                },
            }
        )
        state, description, target_url, _ = status.evaluate_status(api, 8)
        self.assertEqual(state, "failure")
        self.assertIn("cancelled", description)
        self.assertEqual(target_url, "https://example/run/401")

    def test_gate_success_without_heavy_jobs_does_not_pass_status(self) -> None:
        api = RequestAPI(
            {
                "pulls/9": pull(),
                "pulls/9/files": [{"filename": "aiter/ops/matmul.py"}],
                "pulls/9/reviews": [
                    {
                        "commit_id": "head0000000",
                        "state": "APPROVED",
                        "user": {"login": "bob"},
                    }
                ],
                "actions/runs?head_sha=head0000000&per_page=100": {
                    "workflow_runs": [
                        {
                            "id": 501,
                            "name": "Aiter Test",
                            "event": "pull_request",
                            "status": "completed",
                            "html_url": "https://example/run/501",
                            "created_at": "2026-01-01T00:00:01Z",
                        }
                    ]
                },
                "actions/runs/501/jobs?per_page=100&page=1": {
                    "jobs": [
                        {
                            "name": "Aiter Test Gate",
                            "status": "completed",
                            "conclusion": "success",
                        },
                        {
                            "name": "Standard Tests (1 GPU)",
                            "status": "completed",
                            "conclusion": "skipped",
                        },
                        {
                            "name": "Standard Test Results",
                            "status": "completed",
                            "conclusion": "skipped",
                        },
                    ]
                },
            }
        )
        state, description, target_url, _ = status.evaluate_status(api, 9)
        self.assertEqual(state, "pending")
        self.assertIn("Waiting for Aiter heavy CI run", description)
        self.assertEqual(target_url, "https://example/pr")

    def test_empty_gate_success_does_not_hide_older_valid_success(self) -> None:
        api = RequestAPI(
            {
                "pulls/10": pull(),
                "pulls/10/files": [{"filename": "aiter/ops/matmul.py"}],
                "pulls/10/reviews": [
                    {
                        "commit_id": "head0000000",
                        "state": "APPROVED",
                        "user": {"login": "bob"},
                    }
                ],
                "actions/runs?head_sha=head0000000&per_page=100": {
                    "workflow_runs": [
                        {
                            "id": 601,
                            "name": "Aiter Test",
                            "event": "pull_request",
                            "status": "completed",
                            "html_url": "https://example/run/601",
                            "created_at": "2026-01-01T00:00:02Z",
                        },
                        {
                            "id": 602,
                            "name": "Aiter Test",
                            "event": "pull_request_review",
                            "status": "completed",
                            "html_url": "https://example/run/602",
                            "created_at": "2026-01-01T00:00:01Z",
                        },
                    ]
                },
                "actions/runs/601/jobs?per_page=100&page=1": {
                    "jobs": [
                        {
                            "name": "Aiter Test Gate",
                            "status": "completed",
                            "conclusion": "success",
                        }
                    ]
                },
                "actions/runs/602/jobs?per_page=100&page=1": {
                    "jobs": [
                        {
                            "name": "Aiter Test Gate",
                            "status": "completed",
                            "conclusion": "success",
                        },
                        {
                            "name": "Standard Test Results",
                            "status": "completed",
                            "conclusion": "success",
                        },
                    ]
                },
            }
        )
        state, description, target_url, _ = status.evaluate_status(api, 10)
        self.assertEqual(state, "success")
        self.assertIn("passed", description)
        self.assertEqual(target_url, "https://example/run/602")

    def test_gate_result_sets_success_or_failure(self) -> None:
        base = {
            "pulls/5": pull(),
            "pulls/5/files": [{"filename": "aiter/ops/matmul.py"}],
            "pulls/5/reviews": [
                {
                    "commit_id": "head0000000",
                    "state": "APPROVED",
                    "user": {"login": "bob"},
                }
            ],
            "actions/runs?head_sha=head0000000&per_page=100": {
                "workflow_runs": [
                    {
                        "id": 102,
                        "name": "Aiter Test",
                        "event": "pull_request_review",
                        "status": "completed",
                        "html_url": "https://example/run/102",
                        "created_at": "2026-01-01T00:00:00Z",
                    }
                ]
            },
        }
        passed = RequestAPI(
            {
                **base,
                "actions/runs/102/jobs?per_page=100&page=1": {
                    "jobs": [
                        {
                            "name": "Aiter Test Gate",
                            "status": "completed",
                            "conclusion": "success",
                        },
                        {
                            "name": "Standard Test Results",
                            "status": "completed",
                            "conclusion": "success",
                        },
                    ]
                },
            }
        )
        self.assertEqual(status.evaluate_status(passed, 5)[0], "success")

        failed = RequestAPI(
            {
                **base,
                "actions/runs/102/jobs?per_page=100&page=1": {
                    "jobs": [
                        {
                            "name": "Aiter Test Gate",
                            "status": "completed",
                            "conclusion": "failure",
                        }
                    ]
                },
            }
        )
        self.assertEqual(status.evaluate_status(failed, 5)[0], "failure")

    def test_status_write_is_idempotent(self) -> None:
        api = RequestAPI(
            {
                "commits/head/statuses?per_page=100": [
                    {
                        "context": status.CONTEXT,
                        "state": "pending",
                        "description": "Waiting for non-author approval",
                        "target_url": "https://example/pr",
                    }
                ]
            }
        )
        status.post_status(
            api,
            "head",
            "pending",
            "Waiting for non-author approval",
            "https://example/pr",
        )
        self.assertEqual(len(api.requests), 1)

    def test_workflow_run_resolution_uses_global_search_api(self) -> None:
        api = RequestAPI(
            {
                "https://api.github.com/search/issues?q=repo%3AROCm%2Faiter+is%3Apr+is%3Aopen+abc1230000000000000000000000000000000000&per_page=100": {
                    "items": [{"number": 42}]
                }
            }
        )
        number = status.resolve_pr_number(
            api,
            {"WORKFLOW_HEAD_SHA": "abc1230000000000000000000000000000000000"},
        )
        self.assertEqual(number, 42)


if __name__ == "__main__":
    unittest.main(verbosity=2)
