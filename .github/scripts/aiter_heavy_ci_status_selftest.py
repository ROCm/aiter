#!/usr/bin/env python3
"""Regression tests for aiter_heavy_ci_status.py."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from typing import Any

SCRIPT = Path(__file__).with_name("aiter_heavy_ci_status.py")
sys.path.insert(0, str(SCRIPT.parent))
SPEC = importlib.util.spec_from_file_location("aiter_heavy_ci_status", SCRIPT)
assert SPEC and SPEC.loader
status = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = status
SPEC.loader.exec_module(status)

GATE_SCRIPT = Path(__file__).with_name("run_ci_label_gate.py")
GATE_SPEC = importlib.util.spec_from_file_location(
    "run_ci_label_gate_selftest", GATE_SCRIPT
)
assert GATE_SPEC and GATE_SPEC.loader
run_ci_gate = importlib.util.module_from_spec(GATE_SPEC)
sys.modules[GATE_SPEC.name] = run_ci_gate
GATE_SPEC.loader.exec_module(run_ci_gate)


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


def run_ci_auth(
    pr_number: int, actor: str = "bob", head: str = "head0000000"
) -> dict[str, Any]:
    return {
        f"issues/{pr_number}/timeline": [
            {
                "id": 1,
                "event": "head_ref_force_pushed",
                "commit_id": head,
                "created_at": "2026-01-01T00:00:00Z",
            },
            {
                "id": 2,
                "event": "labeled",
                "label": {"name": "run-ci"},
                "actor": {"login": actor},
                "created_at": "2026-01-01T00:00:01Z",
            },
        ],
        f"commits/{head}/statuses": [
            {
                "id": 3,
                "context": "ci/aiter-run-ci-approved",
                "state": "success",
                "creator": {"login": "github-actions[bot]"},
                "created_at": "2026-01-01T00:00:02Z",
            }
        ],
    }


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

    def test_pending_until_authorized_run_ci_label(self) -> None:
        api = RequestAPI(
            {
                "pulls/2": pull(),
                "pulls/2/files": [{"filename": "aiter/ops/matmul.py"}],
                "issues/2/timeline": [],
            }
        )
        state, description, _, _ = status.evaluate_status(api, 2)
        self.assertEqual(state, "pending")
        self.assertIn("run-ci", description)

    def test_run_ci_label_without_app_approval_does_not_authorize(self) -> None:
        api = RequestAPI(
            {
                "pulls/3": pull(),
                "pulls/3/files": [{"filename": "aiter/ops/matmul.py"}],
                "issues/3/timeline": [
                    {
                        "id": 1,
                        "event": "labeled",
                        "label": {"name": "run-ci"},
                        "actor": {"login": "alice"},
                        "created_at": "2026-01-01T00:00:01Z",
                    }
                ],
            }
        )
        state, description, _, _ = status.evaluate_status(api, 3)
        self.assertEqual(state, "pending")
        self.assertIn("missing-run-ci-approval-status", description)

    def test_old_app_approval_does_not_authorize_readded_run_ci_label(self) -> None:
        api = RequestAPI(
            {
                "pulls/33": pull(),
                "pulls/33/files": [{"filename": "aiter/ops/matmul.py"}],
                "issues/33/timeline": [
                    {
                        "id": 1,
                        "event": "labeled",
                        "label": {"name": "run-ci"},
                        "actor": {"login": "bob"},
                        "created_at": "2026-01-01T00:00:01Z",
                    }
                ],
                "commits/head0000000/statuses": [
                    {
                        "id": 2,
                        "context": "ci/aiter-run-ci-approved",
                        "state": "success",
                        "creator": {"login": "github-actions[bot]"},
                        "created_at": "2026-01-01T00:00:00Z",
                    }
                ],
            }
        )
        state, description, _, _ = status.evaluate_status(api, 33)
        self.assertEqual(state, "pending")
        self.assertIn("run-ci-approval-before-label", description)

    def test_app_approval_from_wrong_creator_does_not_authorize(self) -> None:
        api = RequestAPI(
            {
                "pulls/35": pull(),
                "pulls/35/files": [{"filename": "aiter/ops/matmul.py"}],
                "issues/35/timeline": [
                    {
                        "id": 1,
                        "event": "labeled",
                        "label": {"name": "run-ci"},
                        "actor": {"login": "bob"},
                        "created_at": "2026-01-01T00:00:01Z",
                    }
                ],
                "commits/head0000000/statuses": [
                    {
                        "id": 2,
                        "context": "ci/aiter-run-ci-approved",
                        "state": "success",
                        "creator": {"login": "aiter-ci[bot]"},
                        "created_at": "2026-01-01T00:00:02Z",
                    }
                ],
            }
        )
        state, description, _, _ = status.evaluate_status(api, 35)
        self.assertEqual(state, "pending")
        self.assertIn("run-ci-approval-status-wrong-creator", description)

    def test_persistent_run_ci_label_allows_current_head_approval(self) -> None:
        api = RequestAPI(
            {
                "pulls/34": pull(),
                "pulls/34/files": [{"filename": "aiter/ops/matmul.py"}],
                "issues/34/timeline": [
                    {
                        "id": 1,
                        "event": "labeled",
                        "label": {"name": "run-ci"},
                        "actor": {"login": "bob"},
                        "created_at": "2026-01-01T00:00:00Z",
                    },
                    {
                        "id": 2,
                        "event": "head_ref_force_pushed",
                        "commit_id": "head0000000",
                        "created_at": "2026-01-01T00:00:01Z",
                    },
                ],
                "commits/head0000000/statuses": [
                    {
                        "id": 3,
                        "context": "ci/aiter-run-ci-approved",
                        "state": "success",
                        "creator": {"login": "github-actions[bot]"},
                        "created_at": "2026-01-01T00:00:02Z",
                    }
                ],
                "actions/runs?head_sha=head0000000&per_page=100": {"workflow_runs": []},
            }
        )
        state, description, _, _ = status.evaluate_status(api, 34)
        self.assertEqual(state, "pending")
        self.assertEqual(description, "Waiting for Aiter heavy CI run")

    def test_pending_while_aiter_test_run_is_active(self) -> None:
        api = RequestAPI(
            {
                "pulls/4": pull(),
                "pulls/4/files": [{"filename": "aiter/ops/matmul.py"}],
                **run_ci_auth(4),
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
                **run_ci_auth(6),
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
                **run_ci_auth(7),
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
                **run_ci_auth(8),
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
                **run_ci_auth(9),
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
                **run_ci_auth(10),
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
            **run_ci_auth(5),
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

    def test_shared_split_helper_requires_triton_status(self) -> None:
        api = RequestAPI(
            {
                "pulls/11": pull(),
                "pulls/11/files": [{"filename": ".github/scripts/split_tests.sh"}],
                **run_ci_auth(11),
                "actions/runs?head_sha=head0000000&per_page=100": {
                    "workflow_runs": [
                        {
                            "id": 701,
                            "name": "Aiter Test",
                            "event": "pull_request",
                            "status": "completed",
                            "html_url": "https://example/run/701",
                            "created_at": "2026-01-01T00:00:01Z",
                        }
                    ]
                },
                "actions/runs/701/jobs?per_page=100&page=1": {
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
        state, description, target_url, _ = status.evaluate_status(api, 11)
        self.assertEqual(state, "pending")
        self.assertEqual(description, "Waiting for Triton CI run")
        self.assertEqual(target_url, "https://example/pr")

    def test_status_write_is_idempotent(self) -> None:
        api = RequestAPI(
            {
                "commits/head/statuses?per_page=100": [
                    {
                        "context": status.CONTEXT,
                        "state": "pending",
                        "description": "Waiting for authorized run-ci label",
                        "target_url": "https://example/pr",
                    }
                ]
            }
        )
        status.post_status(
            api,
            "head",
            "pending",
            "Waiting for authorized run-ci label",
            "https://example/pr",
        )
        self.assertEqual(len(api.requests), 1)

    def test_status_write_compares_only_latest_status(self) -> None:
        # A success overwritten by pending must be restored when the
        # evaluator computes success again.
        api = RequestAPI(
            {
                "commits/head/statuses?per_page=100": [
                    {
                        "context": status.CONTEXT,
                        "state": "pending",
                        "description": "Aiter heavy CI is running",
                        "target_url": "https://example/run",
                    },
                    {
                        "context": status.CONTEXT,
                        "state": "success",
                        "description": "Aiter heavy CI passed",
                        "target_url": "https://example/run",
                    },
                ]
            }
        )
        status.post_status(
            api, "head", "success", "Aiter heavy CI passed", "https://example/run"
        )
        self.assertEqual(len(api.requests), 2)
        self.assertEqual(api.requests[1][:2], ("statuses/head", "POST"))
        self.assertEqual(api.requests[1][2]["state"], "success")

    def test_status_write_ignores_other_contexts(self) -> None:
        api = RequestAPI(
            {
                "commits/head/statuses?per_page=100": [
                    {
                        "context": "ci/other",
                        "state": "success",
                        "description": "Aiter heavy CI passed",
                        "target_url": "https://example/run",
                    },
                    {
                        "context": status.CONTEXT,
                        "state": "success",
                        "description": "Aiter heavy CI passed",
                        "target_url": "https://example/run",
                    },
                ]
            }
        )
        status.post_status(
            api, "head", "success", "Aiter heavy CI passed", "https://example/run"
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


class RunCiLabelGateSelftest(unittest.TestCase):
    def api(
        self,
        timeline: list[dict[str, Any]] | None = None,
        statuses: list[dict[str, Any]] | None = None,
    ) -> RequestAPI:
        return RequestAPI(
            {
                "issues/1/timeline": timeline or [],
                "commits/head/statuses": statuses or [],
            }
        )

    def label_event(self, created_at: str = "2026-01-01T00:00:01Z") -> dict[str, Any]:
        return {
            "id": 2,
            "event": "labeled",
            "label": {"name": "run-ci"},
            "actor": {"login": "bob"},
            "created_at": created_at,
        }

    def approval_status(
        self,
        *,
        state: str = "success",
        creator: str = "github-actions[bot]",
        created_at: str = "2026-01-01T00:00:02Z",
        status_id: int = 1,
    ) -> dict[str, Any]:
        return {
            "id": status_id,
            "context": "ci/aiter-run-ci-approved",
            "state": state,
            "creator": {"login": creator},
            "created_at": created_at,
        }

    def test_missing_label_does_not_authorize(self) -> None:
        result = run_ci_gate.evaluate_run_ci_label(self.api(), 1, "head")

        self.assertFalse(result.authorized)
        self.assertEqual(result.reason, "missing-run-ci-label")

    def test_wrong_status_creator_does_not_authorize(self) -> None:
        result = run_ci_gate.evaluate_run_ci_label(
            self.api(
                [self.label_event()],
                [self.approval_status(creator="aiter-ci[bot]")],
            ),
            1,
            "head",
        )

        self.assertFalse(result.authorized)
        self.assertEqual(result.reason, "run-ci-approval-status-wrong-creator")

    def test_non_success_status_does_not_authorize(self) -> None:
        result = run_ci_gate.evaluate_run_ci_label(
            self.api([self.label_event()], [self.approval_status(state="failure")]),
            1,
            "head",
        )

        self.assertFalse(result.authorized)
        self.assertEqual(result.reason, "run-ci-approval-status-not-success")

    def test_status_older_than_label_does_not_authorize(self) -> None:
        result = run_ci_gate.evaluate_run_ci_label(
            self.api(
                [self.label_event("2026-01-01T00:00:02Z")],
                [self.approval_status(created_at="2026-01-01T00:00:01Z")],
            ),
            1,
            "head",
        )

        self.assertFalse(result.authorized)
        self.assertEqual(result.reason, "run-ci-approval-before-label")

    def test_same_second_status_authorizes_without_cross_id_comparison(self) -> None:
        result = run_ci_gate.evaluate_run_ci_label(
            self.api(
                [self.label_event("2026-01-01T00:00:01Z")],
                [self.approval_status(created_at="2026-01-01T00:00:01Z")],
            ),
            1,
            "head",
        )

        self.assertTrue(result.authorized)
        self.assertEqual(result.reason, "authorized-run-ci-label")


if __name__ == "__main__":
    unittest.main(verbosity=2)
