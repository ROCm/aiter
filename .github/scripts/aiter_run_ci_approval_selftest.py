"""Self-test the Aiter run-ci approval workflow script.

The production logic lives as an actions/github-script block in
``.github/workflows/aiter-run-ci-approval.yml``. This test extracts that block
and runs it under Node with mocked GitHub APIs so the workflow-only behavior can
be checked locally.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "aiter-run-ci-approval.yml"
SCRIPT_INDENT = " " * 12


def extract_github_script() -> str:
    lines = WORKFLOW.read_text(encoding="utf-8").splitlines()
    try:
        start = next(
            idx + 1 for idx, line in enumerate(lines) if line.strip() == "script: |"
        )
    except StopIteration as exc:
        raise AssertionError(f"missing github-script block in {WORKFLOW}") from exc

    script: list[str] = []
    for line in lines[start:]:
        if line.startswith(SCRIPT_INDENT):
            script.append(line[len(SCRIPT_INDENT) :])
            continue
        if not line.strip():
            script.append("")
            continue
        break
    if not script:
        raise AssertionError(f"empty github-script block in {WORKFLOW}")
    return "\n".join(script)


def node_harness(script: str, scenarios: list[dict[str, object]]) -> str:
    return f"""
const scenarios = {json.dumps(scenarios)};

async function approvalScript(scenario, calls) {{
  const context = {{
    repo: {{ owner: 'ROCm', repo: 'aiter' }},
    payload: scenario.payload,
    actor: scenario.actor,
    serverUrl: 'https://github.com',
    runId: 12345,
  }};
  const core = {{
    info: message => calls.push({{ method: 'core.info', message }}),
    warning: message => calls.push({{ method: 'core.warning', message }}),
    summary: {{
      addHeading() {{ return this; }},
      addRaw() {{ return this; }},
      write() {{ calls.push({{ method: 'core.summary.write' }}); return Promise.resolve(); }},
    }},
  }};
  const github = {{
    paginate: async () => scenario.timeline || [],
    rest: {{
      pulls: {{
        get: async () => ({{ data: scenario.live }}),
      }},
      repos: {{
        getCollaboratorPermissionLevel: async (request) => {{
          const permission = (scenario.permissions || {{}})[request.username];
          if (!permission) {{
            const error = new Error(`no permission for ${{request.username}}`);
            error.status = 404;
            throw error;
          }}
          return {{ data: {{ permission }} }};
        }},
        getCommit: async () => ({{ data: scenario.headCommit }}),
        compareCommitsWithBasehead: async (request) => {{
          const comparison = (scenario.comparisons || {{}})[request.basehead];
          if (comparison) {{
            return {{ data: comparison }};
          }}
          return {{ data: {{ status: 'identical', files: [
            {{
              filename: 'aiter/kernel.py',
              status: 'modified',
              additions: 1,
              deletions: 1,
              changes: 2,
              patch: '@@ -1 +1 @@\\n-old\\n+new',
              sha: 'file-sha',
            }},
          ] }} }};
        }},
        createCommitStatus: async (request) => {{
          calls.push({{ method: 'createCommitStatus', request }});
          return {{ data: {{}} }};
        }},
      }},
      issues: {{
        removeLabel: async (request) => {{
          calls.push({{ method: 'removeLabel', request }});
          return {{ data: {{}} }};
        }},
        createComment: async (request) => {{
          calls.push({{ method: 'createComment', request }});
          return {{ data: {{}} }};
        }},
      }},
    }},
  }};

{script}
}}

function assert(condition, message) {{
  if (!condition) {{
    throw new Error(message);
  }}
}}

function callsNamed(calls, name) {{
  return calls.filter(call => call.method === name);
}}

async function main() {{
  for (const scenario of scenarios) {{
    const calls = [];
    await approvalScript(scenario, calls);
    const statusCalls = callsNamed(calls, 'createCommitStatus');
    const removeCalls = callsNamed(calls, 'removeLabel');
    assert(
      statusCalls.length === scenario.expect.statusCalls,
      `${{scenario.name}}: expected ${{scenario.expect.statusCalls}} status calls, got ${{statusCalls.length}}\\n${{JSON.stringify(calls, null, 2)}}`
    );
    assert(
      removeCalls.length === scenario.expect.removeLabelCalls,
      `${{scenario.name}}: expected ${{scenario.expect.removeLabelCalls}} remove-label calls, got ${{removeCalls.length}}\\n${{JSON.stringify(calls, null, 2)}}`
    );
    if (scenario.expect.descriptionIncludes) {{
      assert(
        statusCalls.some(call => (call.request.description || '').includes(scenario.expect.descriptionIncludes)),
        `${{scenario.name}}: no status description included "${{scenario.expect.descriptionIncludes}}"\\n${{JSON.stringify(calls, null, 2)}}`
      );
    }}
    console.log(`${{scenario.name}}: ok`);
  }}
}}

main().catch(error => {{
  console.error(error);
  process.exit(1);
}});
"""


def base_payload(
    action: str, *, head: str = "head", before: str = ""
) -> dict[str, object]:
    payload: dict[str, object] = {
        "action": action,
        "pull_request": {
            "number": 100,
            "head": {"sha": head},
            "base": {"ref": "main", "sha": "base"},
            "user": {"login": "author"},
            "labels": [{"name": "run-ci"}],
        },
    }
    if before:
        payload["before"] = before
    if action == "labeled":
        payload["label"] = {"name": "run-ci"}
    return payload


def live_pr(*, head: str = "head") -> dict[str, object]:
    return {
        "state": "open",
        "head": {"sha": head},
        "base": {"ref": "main", "sha": "base"},
        "user": {"login": "author"},
        "labels": [{"name": "run-ci"}],
    }


def run_ci_label_event(actor: str) -> dict[str, object]:
    return {
        "id": 1,
        "event": "labeled",
        "label": {"name": "run-ci"},
        "actor": {"login": actor},
        "created_at": "2026-12-01T00:00:00Z",
    }


def commit(
    parents: list[str],
    *,
    message: str = "Merge branch 'main' into feature",
    verified: bool = True,
    committer_name: str = "GitHub",
    committer_email: str = "noreply@github.com",
) -> dict[str, object]:
    return {
        "parents": [{"sha": parent} for parent in parents],
        "commit": {
            "message": message,
            "committer": {"name": committer_name, "email": committer_email},
            "verification": {
                "verified": verified,
                "reason": "valid" if verified else "unsigned",
            },
        },
    }


def comparison(
    *,
    status: str = "identical",
    patch: str = "@@ -1 +1 @@\n-old\n+new",
    sha: str = "file-sha",
) -> dict[str, object]:
    return {
        "status": status,
        "files": [
            {
                "filename": "aiter/kernel.py",
                "status": "modified",
                "additions": 1,
                "deletions": 1,
                "changes": 2,
                "patch": patch,
                "sha": sha,
            }
        ],
    }


def scenarios() -> list[dict[str, object]]:
    return [
        {
            "name": "labeled event from write-access non-author approves current head",
            "actor": "maintainer",
            "payload": base_payload("labeled"),
            "live": live_pr(),
            "permissions": {"maintainer": "write"},
            "expect": {
                "statusCalls": 1,
                "removeLabelCalls": 0,
                "descriptionIncludes": "write user @maintainer",
            },
        },
        {
            "name": "trusted GitHub update-branch merge refreshes run-ci approval",
            "actor": "author",
            "payload": base_payload("synchronize", before="old-head"),
            "live": live_pr(),
            "timeline": [run_ci_label_event("maintainer")],
            "permissions": {"maintainer": "write"},
            "headCommit": commit(["old-head", "base"]),
            "expect": {
                "statusCalls": 1,
                "removeLabelCalls": 0,
                "descriptionIncludes": "refreshed from @maintainer",
            },
        },
        {
            "name": "trusted update branch ignores blob sha changes from new base",
            "actor": "author",
            "payload": base_payload("synchronize", before="old-head"),
            "live": live_pr(),
            "timeline": [run_ci_label_event("maintainer")],
            "permissions": {"maintainer": "write"},
            "headCommit": commit(["old-head", "base"]),
            "comparisons": {
                "base...old-head": comparison(sha="old-base-blob-sha"),
                "base...head": comparison(sha="new-base-blob-sha"),
            },
            "expect": {
                "statusCalls": 1,
                "removeLabelCalls": 0,
                "descriptionIncludes": "refreshed from @maintainer",
            },
        },
        {
            "name": "trusted update branch refreshes when only hunk offsets shift",
            "actor": "author",
            "payload": base_payload("synchronize", before="old-head"),
            "live": live_pr(),
            "timeline": [run_ci_label_event("maintainer")],
            "permissions": {"maintainer": "write"},
            "headCommit": commit(["old-head", "base"]),
            "comparisons": {
                "base...old-head": comparison(
                    patch="@@ -949,3 +949,3 @@ jobs:\n context\n-old\n+new\n context",
                ),
                "base...head": comparison(
                    patch="@@ -1032,3 +1032,3 @@ jobs:\n context\n-old\n+new\n context",
                ),
            },
            "expect": {
                "statusCalls": 1,
                "removeLabelCalls": 0,
                "descriptionIncludes": "refreshed from @maintainer",
            },
        },
        {
            "name": "trusted update branch allows base to move after merge",
            "actor": "author",
            "payload": base_payload("synchronize", before="old-head"),
            "live": live_pr(),
            "timeline": [run_ci_label_event("maintainer")],
            "permissions": {"maintainer": "write"},
            "headCommit": commit(["old-head", "base-parent"]),
            "comparisons": {"main...base-parent": comparison(status="behind")},
            "expect": {
                "statusCalls": 1,
                "removeLabelCalls": 0,
                "descriptionIncludes": "refreshed from @maintainer",
            },
        },
        {
            "name": "trusted-shaped update with changed PR diff removes run-ci",
            "actor": "author",
            "payload": base_payload("synchronize", before="old-head"),
            "live": live_pr(),
            "timeline": [run_ci_label_event("maintainer")],
            "permissions": {"maintainer": "write"},
            "headCommit": commit(["old-head", "base"]),
            "comparisons": {
                "base...old-head": comparison(patch="@@ -1 +1 @@\n-old\n+new"),
                "base...head": comparison(
                    patch="@@ -20 +20 @@\n-old\n+conflict-editor-change",
                    sha="changed-file-sha",
                ),
            },
            "expect": {"statusCalls": 0, "removeLabelCalls": 1},
        },
        {
            "name": "base parent not on main removes run-ci",
            "actor": "author",
            "payload": base_payload("synchronize", before="old-head"),
            "live": live_pr(),
            "timeline": [run_ci_label_event("maintainer")],
            "permissions": {"maintainer": "write"},
            "headCommit": commit(["old-head", "base-parent"]),
            "comparisons": {"main...base-parent": comparison(status="diverged")},
            "expect": {"statusCalls": 0, "removeLabelCalls": 1},
        },
        {
            "name": "trusted update-branch parents refresh despite nonstandard message",
            "actor": "author",
            "payload": base_payload("synchronize", before="old-head"),
            "live": live_pr(),
            "timeline": [run_ci_label_event("maintainer")],
            "permissions": {"maintainer": "write"},
            "headCommit": commit(
                ["old-head", "base"], message="Merge main into feature"
            ),
            "expect": {
                "statusCalls": 1,
                "removeLabelCalls": 0,
                "descriptionIncludes": "refreshed from @maintainer",
            },
        },
        {
            "name": "trusted update branch without active run-ci event skips refresh",
            "actor": "author",
            "payload": base_payload("synchronize", before="old-head"),
            "live": live_pr(),
            "timeline": [],
            "permissions": {"maintainer": "write"},
            "headCommit": commit(["old-head", "base"]),
            "expect": {"statusCalls": 0, "removeLabelCalls": 0},
        },
        {
            "name": "ordinary push removes run-ci",
            "actor": "author",
            "payload": base_payload("synchronize", before="old-head"),
            "live": live_pr(),
            "timeline": [run_ci_label_event("maintainer")],
            "permissions": {"maintainer": "write"},
            "headCommit": commit(["old-head"]),
            "expect": {"statusCalls": 0, "removeLabelCalls": 1},
        },
        {
            "name": "spoofed GitHub committer without verification removes run-ci",
            "actor": "author",
            "payload": base_payload("synchronize", before="old-head"),
            "live": live_pr(),
            "timeline": [run_ci_label_event("maintainer")],
            "permissions": {"maintainer": "write"},
            "headCommit": commit(["old-head", "base"], verified=False),
            "expect": {"statusCalls": 0, "removeLabelCalls": 1},
        },
        {
            "name": "self-approved run-ci label on trusted update removes run-ci",
            "actor": "author",
            "payload": base_payload("synchronize", before="old-head"),
            "live": live_pr(),
            "timeline": [run_ci_label_event("author")],
            "permissions": {"author": "write"},
            "headCommit": commit(["old-head", "base"]),
            "expect": {"statusCalls": 0, "removeLabelCalls": 1},
        },
    ]


def main() -> int:
    node = shutil.which("node")
    if node is None:
        raise SystemExit("node is required to self-test the github-script block")

    with tempfile.TemporaryDirectory() as tmpdir:
        harness = Path(tmpdir) / "aiter_run_ci_approval_selftest.js"
        harness.write_text(
            node_harness(extract_github_script(), scenarios()), encoding="utf-8"
        )
        subprocess.run([node, "--check", str(harness)], check=True)
        subprocess.run([node, str(harness)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
