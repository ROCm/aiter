"""Deterministic regression checks for the PR Self-Review gate."""

from __future__ import annotations

import importlib.util
import io
import re
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

SCRIPT = Path(__file__).with_name("pr_self_review.py")
WORKFLOWS = SCRIPT.parent.parent / "workflows"
SPEC = importlib.util.spec_from_file_location("pr_self_review", SCRIPT)
assert SPEC and SPEC.loader
gate = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = gate
SPEC.loader.exec_module(gate)


def valid_body(sha: str = "abcdef1234567890", changed_tests: str = "None.") -> str:
    return f"""## PR Self-Review
### Reviewed revision
{sha}
### Behavior and intent
This changes a specific review-readiness boundary and explains clearly why the previous behavior was insufficient for reliable human review intake.
### Validation and unverified scope
Ran `python selftest.py`; every deterministic scenario passed. No GPU behavior remains unverified because this workflow reads GitHub metadata only.
### PR-specific question
Only trusted default-branch code executes, while pull request text and patches remain untrusted API data and never become executable input.
### Changed op tests
{changed_tests}
## Test plan
This text must stay outside the self-review answer.
"""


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
        self.requests.append((path, "GET", None))
        return self.responses.get(path, [])

    def graphql(self, query: str, variables: dict[str, Any]) -> Any:
        response = self.responses.get("graphql", {})
        if isinstance(response, Exception):
            raise response
        return response


HEAD = "head0000000"
HEAVY_CI = "Aiter Heavy CI Status"


def completed(name: str, conclusion: str = "success") -> dict[str, str]:
    return {"name": name, "status": "completed", "conclusion": conclusion}


def heavy_ci_pr(number: int, paths: list[str], **responses: Any) -> RequestAPI:
    """A ready pull request with answered self-review sections and passing
    Black, Ruff and dependency checks. Its Aiter Test Gate check run was
    skipped, as it is on every head before a maintainer applies run-ci."""
    return RequestAPI(
        {
            f"pulls/{number}": {
                "head": {"sha": HEAD, "ref": "feature"},
                "html_url": f"https://example/pr/{number}",
                "draft": False,
                "title": "change",
                "user": {"login": "alice"},
                "labels": [],
                "body": valid_body(HEAD),
            },
            f"pulls/{number}/files": [
                {"filename": path, "status": "modified"} for path in paths
            ],
            "graphql": {
                "repository": {
                    "pullRequest": {
                        "headRefOid": HEAD,
                        "reviews": {"nodes": []},
                        "reviewThreads": {"nodes": []},
                    }
                }
            },
            f"commits/{HEAD}/check-runs?filter=latest&per_page=100": {
                "check_runs": [
                    completed("Check Code Style with Black"),
                    completed("Check Code Style with Ruff"),
                    completed("Check Repository Dependency"),
                    completed("Aiter Test Gate", "skipped"),
                ]
            },
            **responses,
        }
    )


def run_ci_approved(number: int) -> dict[str, Any]:
    return {
        f"issues/{number}/timeline": [
            {
                "id": 1,
                "event": "labeled",
                "label": {"name": "run-ci"},
                "actor": {"login": "maintainer"},
                "created_at": "2026-01-01T00:00:01Z",
            }
        ],
        f"commits/{HEAD}/statuses": [
            {
                "id": 2,
                "context": "ci/aiter-run-ci-approved",
                "state": "success",
                "creator": {"login": "github-actions[bot]"},
                "created_at": "2026-01-01T00:00:02Z",
            }
        ],
    }


def aiter_test_runs(*runs: tuple) -> dict[str, Any]:
    """Workflow runs on HEAD, newest first: (id, status, jobs), or (id, status, jobs,
    workflow name) for a workflow other than Aiter Test."""
    responses: dict[str, Any] = {
        f"actions/runs?head_sha={HEAD}&per_page=100": {
            "workflow_runs": [
                {
                    "id": run_id,
                    "name": name[0] if name else "Aiter Test",
                    "event": "pull_request",
                    "status": status,
                    "html_url": f"https://example/run/{run_id}",
                    "created_at": f"2026-01-01T00:00:{len(runs) - index:02d}Z",
                }
                for index, (run_id, status, _, *name) in enumerate(runs)
            ]
        }
    }
    for run_id, _, jobs, *_ in runs:
        responses[f"actions/runs/{run_id}/jobs?per_page=100&page=1"] = {"jobs": jobs}
    return responses


class PRSelfReviewSelftest(unittest.TestCase):
    def test_review_events_use_read_only_signal_workflow(self) -> None:
        privileged = (WORKFLOWS / "pr-self-review.yml").read_text()
        signal = (WORKFLOWS / "pr-self-review-signal.yml").read_text()

        self.assertNotRegex(privileged, r"(?m)^  pull_request_review(?:_comment)?:")
        self.assertIn("PR Self-Review Signal", privileged)
        self.assertIn("ref: ${{ github.event.repository.default_branch }}", privileged)
        self.assertRegex(signal, r"(?m)^  pull_request_review:")
        self.assertRegex(signal, r"(?m)^  pull_request_review_comment:")
        self.assertRegex(signal, r"(?ms)^permissions:\s+contents: read\s*$")
        self.assertNotIn("actions/checkout", signal)
        self.assertNotRegex(
            signal, r"(?m)^\s+(?:issues|pull-requests|statuses): write$"
        )

    def test_workflow_gates_drafts_and_passes_event_context(self) -> None:
        privileged = (WORKFLOWS / "pr-self-review.yml").read_text()
        # Draft pull requests stay silent except for the one converted_to_draft
        # run that grays out a stale verdict.
        self.assertIn("github.event.action == 'converted_to_draft'", privileged)
        self.assertIn("github.event.pull_request.draft == false", privileged)
        # The gray-out branch needs the pull-request action to detect the
        # conversion.
        self.assertIn("PR_EVENT_ACTION: ${{ github.event.action }}", privileged)

    def test_sections_stop_at_next_parent_heading(self) -> None:
        issues, answers = gate.validate_author_answers(
            valid_body(), "abcdef1234567890", []
        )
        self.assertEqual(issues, [])
        self.assertEqual(answers["Changed op tests"], "None.")
        self.assertNotIn("Test plan", answers["Changed op tests"])

    def test_untrusted_paths_use_dynamic_code_spans(self) -> None:
        path = "op_tests/[proof](https://evil.example)/`case`.py\nnext"
        rendered = gate.inline_code(path)
        self.assertTrue(rendered.startswith("`` "))
        self.assertTrue(rendered.endswith(" ``"))
        self.assertIn(r"\n", rendered)

        issues, _ = gate.validate_author_answers(
            valid_body(), "abcdef1234567890", [path]
        )
        self.assertIn(rendered, "\n".join(issues))

    def test_ci_requires_success_and_degrades_when_unavailable(self) -> None:
        checks = RequestAPI(
            {
                "commits/head/check-runs?filter=latest&per_page=100": {
                    "check_runs": [
                        {
                            "name": "Black",
                            "status": "completed",
                            "conclusion": "skipped",
                        },
                        {
                            "name": "Ruff",
                            "status": "completed",
                            "conclusion": "success",
                        },
                    ]
                }
            }
        )
        states = gate.inspect_ci(checks, "head")
        self.assertEqual(states["Black"], "failed")
        self.assertEqual(states["Ruff"], "passed")

        unavailable = RequestAPI(
            {
                "pulls/7": {
                    "head": {"sha": "head"},
                    "html_url": "https://example/pr/7",
                    "draft": False,
                    "user": {"login": "alice"},
                    "body": valid_body("head000"),
                },
                "pulls/7/files": [],
                "graphql": {
                    "repository": {
                        "pullRequest": {
                            "headRefOid": "head",
                            "reviews": {"nodes": []},
                            "reviewThreads": {"nodes": []},
                        }
                    }
                },
                "commits/head/check-runs?filter=latest&per_page=100": gate.APIError(
                    "checks unavailable"
                ),
            }
        )
        result = gate.evaluate(unavailable, 7, "shadow")
        self.assertTrue(result.ci_unavailable)
        self.assertTrue(result.ci_pending)
        self.assertEqual(
            {result.ci[name] for name in gate.REQUIRED_CHECKS}, {"unavailable"}
        )

    def test_heavy_ci_row_follows_the_aiter_heavy_ci_status_evaluator(self) -> None:
        # Every case has the skipped Aiter Test Gate check run of heavy_ci_pr:
        # the verdict must come from the evaluator behind the required status.
        gpu = ["aiter/ops/matmul.py"]
        cases = (
            # label, paths, responses, heavy CI row, title, enforce state
            (
                "waiting for a maintainer's run-ci",
                gpu,
                {},
                "awaiting run-ci",
                "# READY FOR HUMAN REVIEW",
                "success",
            ),
            (
                "paths that need no heavy CI",
                [".github/workflows/x.yml", "docs/gate.md", "LICENSE"],
                {},
                "passed",
                "# READY FOR HUMAN REVIEW",
                "success",
            ),
            (
                "a repeat run skipped after heavy CI passed",
                gpu,
                {
                    **run_ci_approved(1),
                    **aiter_test_runs(
                        (702, "completed", [completed("Aiter Test Gate", "skipped")]),
                        (
                            701,
                            "completed",
                            [
                                completed("Aiter Test Gate"),
                                completed("Standard Test Results"),
                            ],
                        ),
                    ),
                },
                "passed",
                "# READY FOR HUMAN REVIEW",
                "success",
            ),
            (
                "heavy CI failed",
                gpu,
                {
                    **run_ci_approved(1),
                    **aiter_test_runs(
                        (701, "completed", [completed("Aiter Test Gate", "failure")])
                    ),
                },
                "failed",
                "# NOT READY FOR HUMAN REVIEW",
                "failure",
            ),
            (
                "Triton CI failed after Aiter heavy CI passed",
                ["aiter/ops/triton/gemm.py"],
                {
                    **run_ci_approved(1),
                    **aiter_test_runs(
                        (
                            702,
                            "completed",
                            [completed("Triton Test Results", "failure")],
                            "Triton Test",
                        ),
                        (
                            701,
                            "completed",
                            [
                                completed("Aiter Test Gate"),
                                completed("Standard Test Results"),
                            ],
                        ),
                    ),
                },
                "failed",
                "# NOT READY FOR HUMAN REVIEW",
                "failure",
            ),
            (
                "heavy CI state unreadable",
                gpu,
                {
                    **run_ci_approved(1),
                    f"actions/runs?head_sha={HEAD}&per_page=100": gate.APIError(
                        "runs unavailable"
                    ),
                },
                "unavailable",
                "# CI IN PROGRESS",
                "pending",
            ),
        )
        for label, paths, responses, row, title, state in cases:
            with self.subTest(label=label):
                result = gate.evaluate(heavy_ci_pr(1, paths, **responses), 1, "enforce")
                body = gate.render(result)
                self.assertTrue(body.startswith(title), body.partition("\n")[0])
                self.assertEqual(result.state(), state)
                self.assertEqual(result.ci.get(HEAVY_CI), row)
                self.assertNotIn("Aiter Test Gate", result.ci)
                self.assertEqual(result.ci_unavailable, row == "unavailable")
                self.assertEqual(
                    gate.should_write("pull_request_target", result),
                    title != "# CI IN PROGRESS",
                )
                self.assertEqual("`run-ci`" in body, row == "awaiting run-ci")

    def test_heavy_ci_uses_the_pull_request_already_read(self) -> None:
        api = heavy_ci_pr(
            1,
            ["aiter/ops/matmul.py"],
            **run_ci_approved(1),
            **aiter_test_runs(
                (
                    701,
                    "completed",
                    [completed("Aiter Test Gate"), completed("Standard Test Results")],
                )
            ),
        )
        result = gate.evaluate(api, 1, "enforce")
        self.assertEqual(result.ci[HEAVY_CI], "passed")
        paths = [path for path, _, _ in api.requests]
        self.assertEqual(paths.count("pulls/1"), 1)
        self.assertEqual(paths.count("pulls/1/files"), 1)

    def test_a_missing_head_sha_reads_as_unavailable(self) -> None:
        api = heavy_ci_pr(1, ["aiter/ops/matmul.py"])
        api.responses["pulls/1"] = {**api.responses["pulls/1"], "head": None}
        result = gate.evaluate(api, 1, "enforce")
        self.assertEqual(result.ci[HEAVY_CI], "unavailable")
        self.assertTrue(result.ci_unavailable)

    def test_status_description_names_the_run_ci_wait(self) -> None:
        result = gate.Result(
            head_sha="head",
            pr_url="https://example/pr/1",
            draft=False,
            mode="enforce",
            question="Why?",
            ci={
                **{name: "passed" for name in gate.REQUIRED_CHECKS},
                HEAVY_CI: "awaiting run-ci",
            },
        )
        for mode in ("enforce", "shadow"):
            with self.subTest(mode=mode):
                result.mode = mode
                api = RequestAPI({"commits/head/statuses?per_page=100": []})
                gate.post_status(
                    api, "head", result, "https://example/comment", "aiter-bot"
                )
                path, method, body = api.requests[-1]
                self.assertEqual((path, method), ("statuses/head", "POST"))
                self.assertEqual(body["state"], "success")
                self.assertIn("maintainer's run-ci", body["description"])

    def test_every_read_uses_the_bot_token(self) -> None:
        # The required Aiter Heavy CI Status shares the workflow token's hourly
        # request limit, so the review must not spend it.
        clients: dict[str, RequestAPI] = {}

        def client(repo: str, token: str) -> RequestAPI:
            clients[token] = heavy_ci_pr(1, ["aiter/ops/matmul.py"])
            return clients[token]

        readers: list[Any] = []

        def evaluate_pull(api: Any, *_: Any) -> tuple[str, str, str, str]:
            readers.append(api)
            return "success", "Aiter heavy CI passed", "", HEAD

        env = {
            "PR_NUMBER": "1",
            "GITHUB_EVENT_NAME": "workflow_dispatch",
            "AITER_BOT_TOKEN": "pat",
            "GH_TOKEN": "workflow",
            "SELF_REVIEW_MODE": "shadow",
        }
        with (
            patch.dict(gate.os.environ, env),
            patch.object(gate, "GitHub", side_effect=client),
            patch.object(gate.heavy_ci, "evaluate_pull", side_effect=evaluate_pull),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(gate.main([]), 0)
        self.assertEqual(list(clients), ["pat"])
        self.assertEqual(readers, [clients["pat"]])

    def test_workflows_follow_the_heavy_ci_evaluator(self) -> None:
        # The verdict changes when Aiter Test or Triton Test completes, so the
        # review must run again then.
        privileged = (WORKFLOWS / "pr-self-review.yml").read_text()
        triggers = re.search(r"(?m)^    workflows: \[(.*)\]$", privileged)
        self.assertIsNotNone(triggers)
        for workflow in (
            gate.heavy_ci.AITER_TEST_WORKFLOW,
            gate.heavy_ci.TRITON_TEST_WORKFLOW,
        ):
            self.assertIn(workflow, triggers.group(1).split(", "))

        # The selftest must run when a script the gate imports changes.
        selftest = (WORKFLOWS / "pr-self-review-selftest.yml").read_text()
        local = {
            Path(module.__file__).name
            for module in list(sys.modules.values())
            if Path(getattr(module, "__file__", None) or "/").parent == SCRIPT.parent
        }
        self.assertIn("aiter_heavy_ci_status.py", local)
        for name in local:
            with self.subTest(script=name):
                self.assertEqual(selftest.count(f"'.github/scripts/{name}'"), 2)

    def test_gpu_pr_waits_while_heavy_ci_runs(self) -> None:
        api = heavy_ci_pr(
            10,
            ["aiter/ops/matmul.py"],
            **run_ci_approved(10),
            **aiter_test_runs((701, "in_progress", [])),
        )
        result = gate.evaluate(api, 10, "shadow")
        self.assertEqual(result.ci[HEAVY_CI], "pending")
        self.assertTrue(result.ci_pending)
        self.assertTrue(gate.render(result).startswith("# CI IN PROGRESS"))
        # No event may turn incomplete evidence into a verdict; only a manual
        # refresh writes the neutral progress report.
        self.assertFalse(gate.should_write("pull_request_target", result))
        self.assertFalse(gate.should_write("workflow_run", result))
        self.assertTrue(gate.should_write("workflow_dispatch", result))

    def test_titles_separate_author_input_ci_progress_and_verdict(self) -> None:
        common = {
            "head_sha": "a" * 40,
            "pr_url": "https://example/pr/1",
            "draft": False,
            "mode": "enforce",
            "question": "Why?",
        }
        passed = {name: "passed" for name in gate.REQUIRED_CHECKS}

        waiting = gate.Result(
            **common, author_issues=["missing `### Reviewed revision`"], ci=passed
        )
        self.assertTrue(gate.render(waiting).startswith("# WAITING ON AUTHOR"))

        in_progress = gate.Result(**common, ci={**passed, HEAVY_CI: "missing"})
        self.assertTrue(gate.render(in_progress).startswith("# CI IN PROGRESS"))

        ready = gate.Result(**common, ci=passed)
        self.assertTrue(gate.render(ready).startswith("# READY FOR HUMAN REVIEW"))

        failed = gate.Result(**common, ci={**passed, "Ruff": "failed"})
        self.assertTrue(gate.render(failed).startswith("# NOT READY FOR HUMAN REVIEW"))

        incomplete = gate.Result(
            **common, ci={**passed, "Ruff": "failed", HEAVY_CI: "missing"}
        )
        self.assertTrue(gate.render(incomplete).startswith("# CI IN PROGRESS"))

    def test_pending_ci_refreshes_a_stale_author_warning_in_place(self) -> None:
        result = gate.Result(
            head_sha="a" * 40,
            pr_url="https://example/pr/1",
            draft=False,
            mode="enforce",
            question="Why?",
            ci={"Black": "missing"},
        )
        warning = f"# WAITING ON AUTHOR\n\n{gate.MARKER}"
        verdict = f"# READY FOR HUMAN REVIEW\n\n{gate.MARKER}"
        progress = gate.render(result)
        url = "https://example/comment"
        cases = (
            ("stale warning", "aiter-bot", warning, True, True),
            ("status retry", "aiter-bot", progress, False, True),
            ("author comment", "contributor", warning, False, False),
            ("existing verdict", "aiter-bot", verdict, False, False),
            ("no comment", "", "", False, False),
        )
        env = {
            "PR_NUMBER": "1",
            "GITHUB_EVENT_NAME": "pull_request_target",
            "PR_EVENT_ACTION": "edited",
            "SELF_REVIEW_MODE": "enforce",
        }
        for label, login, body, patch_comment, post_status in cases:
            with self.subTest(label=label):
                api = RequestAPI(
                    {
                        "issues/1/comments": (
                            [
                                {
                                    "id": 10,
                                    "body": body,
                                    "html_url": url,
                                    "user": {"login": login},
                                }
                            ]
                            if login
                            else []
                        ),
                        "issues/comments/10": {"html_url": url},
                        f"commits/{result.head_sha}/statuses?per_page=100": [],
                        "graphql": {"viewer": {"login": "aiter-bot"}},
                    }
                )
                with (
                    patch.dict(gate.os.environ, env),
                    patch.object(gate, "GitHub", return_value=api),
                    patch.object(gate, "evaluate", return_value=result),
                    redirect_stdout(io.StringIO()),
                ):
                    self.assertEqual(gate.main(["--apply"]), 0)

                writes = [request for request in api.requests if request[1] != "GET"]
                expected = []
                if patch_comment:
                    expected.append(("issues/comments/10", "PATCH", {"body": progress}))
                if post_status:
                    expected.append(
                        (
                            f"statuses/{result.head_sha}",
                            "POST",
                            {
                                "state": "pending",
                                "context": gate.STATUS_CONTEXT,
                                "description": "waiting for required CI",
                                "target_url": url,
                            },
                        )
                    )
                self.assertEqual(writes, expected)

    def test_drafts_stay_silent_except_the_conversion_gray_out(self) -> None:
        note = gate.render_draft_note("b" * 40, "shadow")
        self.assertIn("# DRAFT — evaluation paused", note)
        self.assertIn("no verdict applies", note)
        self.assertIn(gate.MARKER, note)

        common = {
            "head_sha": "a" * 40,
            "pr_url": "https://example/pr/1",
            "mode": "shadow",
            "question": "Why?",
            "ci": {name: "passed" for name in gate.REQUIRED_CHECKS},
        }
        draft = gate.Result(**common, draft=True)
        for event in ("pull_request_target", "workflow_run", "workflow_dispatch"):
            self.assertFalse(gate.should_write(event, draft))

    def test_author_facing_findings_post_before_ci_completes(self) -> None:
        common = {
            "head_sha": "a" * 40,
            "pr_url": "https://example/pr/1",
            "draft": False,
            "mode": "shadow",
            "question": "Why?",
            "ci": {
                "Black": "passed",
                "Ruff": "passed",
                "Repository dependency": "passed",
                HEAVY_CI: "missing",
            },
        }
        missing_answers = gate.Result(
            **common, author_issues=["`Behavior and intent` has no substantive answer"]
        )
        self.assertTrue(gate.render(missing_answers).startswith("# WAITING ON AUTHOR"))
        self.assertTrue(gate.should_write("pull_request_target", missing_answers))

        dirty_diff = gate.Result(
            **common,
            hygiene_issues=["generated/debug artifact is committed: `x.pyc`"],
        )
        self.assertTrue(gate.should_write("pull_request_target", dirty_diff))

        # Once the evidence is complete, any event may carry the verdict: an
        # author who fixes their answers after CI finished must not wait for a
        # workflow completion that will never come.
        complete = gate.Result(
            **{**common, "ci": {name: "passed" for name in gate.REQUIRED_CHECKS}}
        )
        self.assertTrue(gate.should_write("pull_request_target", complete))
        self.assertTrue(gate.should_write("workflow_run", complete))

    def test_fork_workflow_run_resolves_by_head_identity(self) -> None:
        api = RequestAPI({})
        api.responses[
            "pulls?state=open&base=main&head=fork-owner%3Afeature%2Fbranch&per_page=100"
        ] = [
            {"number": 41, "head": {"sha": "other"}},
            {"number": 42, "head": {"sha": "fork-sha"}},
        ]
        self.assertEqual(
            gate.find_workflow_pr(api, "fork-owner", "feature/branch", "fork-sha"),
            42,
        )

    def test_copilot_requires_a_substantive_author_reply(self) -> None:
        def inspect(replies: list[dict[str, Any]], outdated: bool = False):
            api = RequestAPI(
                {
                    "graphql": {
                        "repository": {
                            "pullRequest": {
                                "headRefOid": "head",
                                "reviews": {
                                    "nodes": [
                                        {
                                            "author": {
                                                "login": "copilot-reviewer[bot]"
                                            },
                                            "body": "reviewed",
                                            "commit": {"oid": "head"},
                                        }
                                    ]
                                },
                                "reviewThreads": {
                                    "nodes": [
                                        {
                                            "isResolved": False,
                                            "isOutdated": outdated,
                                            "comments": {
                                                "nodes": [
                                                    {
                                                        "author": {
                                                            "login": "copilot-reviewer[bot]"
                                                        },
                                                        "body": "finding",
                                                    },
                                                    *replies,
                                                ]
                                            },
                                        }
                                    ]
                                },
                            }
                        }
                    }
                }
            )
            return gate.inspect_copilot(api, 7, "alice")

        issues, _ = inspect([])
        self.assertEqual(len(issues), 1)
        issues, _ = inspect([{"author": {"login": "alice"}, "body": "done"}])
        self.assertEqual(len(issues), 1)
        issues, advisories = inspect(
            [
                {
                    "author": {"login": "alice"},
                    "body": "Fixed the bounds check and added the missing validation.",
                }
            ]
        )
        self.assertEqual(issues, [])
        self.assertEqual(len(advisories), 1)
        issues, _ = inspect([], outdated=True)
        self.assertEqual(issues, [])

    def test_pagination_covers_githubs_pr_file_limit(self) -> None:
        class PagedAPI(gate.GitHub):
            def __init__(self) -> None:
                super().__init__("ROCm/aiter", "")
                self.calls = 0

            def request(self, path: str, method: str = "GET", body: Any = None) -> Any:
                self.calls += 1
                page = int(re.search(r"[?&]page=(\d+)", path).group(1))
                return [page] * 100 if page <= 30 else []

        api = PagedAPI()
        self.assertEqual(len(api.pages("pulls/1/files")), 3_000)
        self.assertEqual(api.calls, 30)

    def test_draft_and_ci_state_control_readiness(self) -> None:
        common = {
            "head_sha": "a" * 40,
            "pr_url": "https://example/pr/1",
            "mode": "enforce",
            "question": "Why?",
            "answers": {name: "answer" for name in gate.SECTION_NAMES[1:]},
        }
        passed = {name: "passed" for name in gate.REQUIRED_CHECKS}
        draft = gate.Result(**common, draft=True, ci=passed)
        self.assertEqual(draft.state(), "failure")
        self.assertTrue(gate.render(draft).startswith("# NOT READY"))

        ready = gate.Result(**common, draft=False, ci=passed)
        self.assertEqual(ready.state(), "success")
        self.assertTrue(gate.render(ready).startswith("# READY"))

    def test_rendering_is_bounded(self) -> None:
        result = gate.Result(
            head_sha="a" * 40,
            pr_url="https://example/pr/1",
            draft=False,
            mode="shadow",
            question="Why?",
            copilot_issues=[f"finding {index}" for index in range(1_000)],
            hygiene_issues=[f"hygiene {index}" for index in range(1_000)],
            ci={name: "passed" for name in gate.REQUIRED_CHECKS},
            answers={name: "x" * 20_000 for name in gate.SECTION_NAMES[1:]},
        )
        body = gate.render(result)
        self.assertLess(len(body), 65_536)
        self.assertIn("additional finding(s) omitted", body)
        self.assertIn("truncated in readiness report", body)

    def test_status_write_is_idempotent_and_bot_owned(self) -> None:
        result = gate.Result(
            head_sha="head",
            pr_url="https://example/pr/1",
            draft=False,
            mode="shadow",
            question="Why?",
            ci={name: "pending" for name in gate.REQUIRED_CHECKS},
        )
        status = {
            "context": gate.STATUS_CONTEXT,
            "state": "success",
            "description": "shadow: 0 blocker(s), CI pending",
            "target_url": "https://example/comment",
            "creator": {"login": "github-actions[bot]"},
        }
        matching = RequestAPI({"commits/head/statuses?per_page=100": [status]})
        gate.post_status(
            matching, "head", result, "https://example/comment", "github-actions[bot]"
        )
        self.assertEqual(len(matching.requests), 1)

        status["creator"] = {"login": "attacker"}
        spoof = RequestAPI({"commits/head/statuses?per_page=100": [status]})
        gate.post_status(
            spoof, "head", result, "https://example/comment", "github-actions[bot]"
        )
        self.assertEqual(spoof.requests[-1][1], "POST")

    def test_status_write_recognizes_pat_owned_status(self) -> None:
        result = gate.Result(
            head_sha="head",
            pr_url="https://example/pr/1",
            draft=False,
            mode="shadow",
            question="Why?",
            ci={name: "pending" for name in gate.REQUIRED_CHECKS},
        )
        status = {
            "context": gate.STATUS_CONTEXT,
            "state": "success",
            "description": "shadow: 0 blocker(s), CI pending",
            "target_url": "https://example/comment",
            "creator": {"login": "Aiter-Bot"},
        }
        api = RequestAPI({"commits/head/statuses?per_page=100": [status]})
        gate.post_status(api, "head", result, "https://example/comment", "aiter-bot")
        self.assertEqual(len(api.requests), 1)

    def test_sticky_comment_rejects_spoof_and_skips_noop(self) -> None:
        body = "report " + gate.MARKER
        spoof = RequestAPI(
            {
                "issues/1/comments": [
                    {"id": 9, "body": body, "user": {"login": "attacker"}}
                ],
                "issues/1/comments#post": {"html_url": "https://example/new"},
            }
        )

        def spoof_request(path: str, method: str = "GET", body: Any = None) -> Any:
            spoof.requests.append((path, method, body))
            if method == "POST":
                return {"html_url": "https://example/new"}
            return spoof.responses.get(path)

        spoof.request = spoof_request
        self.assertEqual(
            gate.upsert_comment(spoof, 1, body, "github-actions[bot]"),
            "https://example/new",
        )
        self.assertEqual(spoof.requests[-1][1], "POST")

        existing = RequestAPI(
            {
                "issues/1/comments": [
                    {
                        "id": 10,
                        "body": body,
                        "html_url": "https://example/existing",
                        "user": {"login": "github-actions[bot]"},
                    }
                ]
            }
        )
        self.assertEqual(
            gate.upsert_comment(existing, 1, body, "github-actions[bot]"),
            "https://example/existing",
        )
        writes = [request for request in existing.requests if request[1] != "GET"]
        self.assertEqual(writes, [])

    def test_pat_owned_comment_is_updated_not_reposted(self) -> None:
        body = "report v2 " + gate.MARKER
        api = RequestAPI(
            {
                "issues/1/comments": [
                    {
                        "id": 11,
                        "body": "report v1 " + gate.MARKER,
                        "html_url": "https://example/old",
                        "user": {"login": "aiter-bot"},
                    }
                ],
                "issues/comments/11": {"html_url": "https://example/updated"},
            }
        )
        self.assertEqual(
            gate.upsert_comment(api, 1, body, "aiter-bot"),
            "https://example/updated",
        )
        self.assertEqual(api.requests[-1][1], "PATCH")

    def test_resolve_own_login_falls_back_when_viewer_fails(self) -> None:
        viewer = RequestAPI({"graphql": {"viewer": {"login": "Aiter-Bot"}}})
        self.assertEqual(gate.resolve_own_login(viewer), "aiter-bot")

        failing = RequestAPI({"graphql": gate.APIError("viewer query failed")})
        self.assertEqual(gate.resolve_own_login(failing), "github-actions[bot]")

    def test_writer_token_prefers_pat_but_falls_back_to_github_token(self) -> None:
        self.assertEqual(
            gate.writer_token({"AITER_BOT_TOKEN": "pat", "GH_TOKEN": "gh"}), "pat"
        )
        self.assertEqual(
            gate.writer_token({"AITER_BOT_TOKEN": "", "GH_TOKEN": "gh"}), "gh"
        )
        self.assertEqual(gate.writer_token({"GH_TOKEN": "gh"}), "gh")
        self.assertEqual(gate.writer_token({}), "")

    def test_module_from_spec_loads_without_sys_modules_entry(self):
        name = "_pr_self_review_unregistered_test"
        self.assertNotIn(name, sys.modules)
        spec = importlib.util.spec_from_file_location(name, SCRIPT)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertEqual(mod.STATUS_CONTEXT, gate.STATUS_CONTEXT)


if __name__ == "__main__":
    unittest.main(verbosity=2)
