# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Pin GitHub Action refs in same-repository Dependabot PRs.

Dependabot's `github-actions` updater bumps action tags, but the security
scan requires immutable action refs. This script runs from a trusted scheduled
or manually dispatched workflow, verifies that each candidate PR is a
same-repository Dependabot PR, checks out the PR branch without executing its
code, rewrites external `uses:` refs added or updated by the Dependabot diff
from tags to commit SHAs, and pushes only when a rewrite was needed.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

GITHUB_API = os.environ.get("GITHUB_API_URL", "https://api.github.com")
DEPENDABOT_LOGIN = "dependabot[bot]"
COMMIT_MESSAGE = "chore(deps): pin GitHub Actions to resolved commits"

USES_RE = re.compile(
    r"^(?P<indent>\s*(?:-\s*)?uses:\s*)"
    r"(?P<quote>[\"']?)"
    r"(?P<spec>[^\"'\s#]+)"
    r"(?P=quote)"
    r"(?P<suffix>\s*(?:#.*)?)$"
)
FULL_SHA_RE = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)
SAFE_BRANCH_RE = re.compile(r"^[A-Za-z0-9._/-]+$")
HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(?P<start>\d+)(?:,\d+)? @@")


@dataclass(frozen=True)
class DependabotPR:
    number: int
    head_ref: str
    head_sha: str


def run(cmd: list[str], *, cwd: Path | None = None, capture: bool = False) -> str:
    completed = subprocess.run(
        cmd,
        cwd=cwd,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
    )
    return completed.stdout if capture else ""


def require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"missing required environment variable: {name}")
    return value


def github_json(path: str) -> object:
    token = require_env("GH_TOKEN")
    request = urllib.request.Request(
        f"{GITHUB_API}{path}",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"GitHub API request failed for {path}: {exc.code} {body}")


def validate_branch_name(branch: str) -> None:
    if not SAFE_BRANCH_RE.fullmatch(branch):
        raise RuntimeError(f"unsafe branch name: {branch!r}")
    if branch.startswith(("/", "-")) or branch.endswith("/") or ".." in branch:
        raise RuntimeError(f"unsafe branch name: {branch!r}")


def validate_dependabot_pr(pr: object) -> DependabotPR | None:
    if not isinstance(pr, dict):
        raise TypeError("GitHub API returned a non-object PR payload")
    repo = require_env("GITHUB_REPOSITORY")
    pr_number = int(pr["number"])
    pr = github_json(f"/repos/{repo}/pulls/{pr_number}")
    if not isinstance(pr, dict):
        raise TypeError(f"GitHub API returned a non-object payload for PR #{pr_number}")
    author = (pr.get("user") or {}).get("login", "")
    head = pr.get("head") or {}
    base = pr.get("base") or {}
    head_repo = (head.get("repo") or {}).get("full_name", "")
    base_repo = (base.get("repo") or {}).get("full_name", "")
    head_ref = str(head.get("ref") or "")
    head_sha = str(head.get("sha") or "")

    if author != DEPENDABOT_LOGIN:
        print(f"Skipping PR #{pr_number}: author is {author!r}, not {DEPENDABOT_LOGIN}")
        return None
    if head_repo != repo or base_repo != repo:
        print(
            f"Skipping PR #{pr_number}: only same-repository Dependabot PRs are supported "
            f"(head={head_repo!r}, base={base_repo!r}, repo={repo!r})"
        )
        return None
    validate_branch_name(head_ref)
    if not FULL_SHA_RE.fullmatch(head_sha):
        raise RuntimeError(f"invalid head SHA for PR #{pr_number}: {head_sha!r}")
    return DependabotPR(number=pr_number, head_ref=head_ref, head_sha=head_sha)


def list_dependabot_prs() -> list[DependabotPR]:
    repo = require_env("GITHUB_REPOSITORY")
    pr_number_raw = os.environ.get("WORKFLOW_RUN_PR_NUMBER", "").strip()
    if pr_number_raw:
        try:
            pr_number = int(pr_number_raw)
        except ValueError as exc:
            raise RuntimeError(f"invalid PR number: {pr_number_raw!r}") from exc
        pr = github_json(f"/repos/{repo}/pulls/{pr_number}")
        candidate = validate_dependabot_pr(pr)
        return [candidate] if candidate is not None else []

    pulls = github_json(f"/repos/{repo}/pulls?state=open&per_page=100")
    if not isinstance(pulls, list):
        raise TypeError("GitHub API returned a non-list open PR payload")

    candidates: list[DependabotPR] = []
    for item in pulls:
        if not isinstance(item, dict):
            continue
        if (item.get("user") or {}).get("login", "") != DEPENDABOT_LOGIN:
            continue
        candidate = validate_dependabot_pr(item)
        if candidate is not None:
            candidates.append(candidate)
    return candidates


def checkout_pr_branch(head_ref: str) -> None:
    run(
        [
            "git",
            "fetch",
            "--no-tags",
            "origin",
            f"+refs/heads/{head_ref}:refs/remotes/origin/{head_ref}",
        ]
    )
    run(
        [
            "git",
            "checkout",
            "-B",
            "dependabot-pin-actions",
            f"refs/remotes/origin/{head_ref}",
        ]
    )


def verify_checked_out_head(expected_sha: str) -> None:
    actual_sha = run(["git", "rev-parse", "HEAD"], capture=True).strip()
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"checked out Dependabot branch at {actual_sha}, expected {expected_sha}"
        )


def is_audited_path(path: str) -> bool:
    normalized = path.replace("\\", "/")
    if normalized.startswith(".github/workflows/") and normalized.endswith(
        (".yml", ".yaml")
    ):
        return True
    if normalized.startswith(".github/actions/") and normalized.endswith(
        ("/action.yml", "/action.yaml")
    ):
        return True
    return normalized in {"action.yml", "action.yaml"}


def added_lines_from_patch(patch: str) -> set[int]:
    lines: set[int] = set()
    new_line: int | None = None
    for patch_line in patch.splitlines():
        hunk = HUNK_RE.match(patch_line)
        if hunk:
            new_line = int(hunk.group("start"))
            continue
        if new_line is None or patch_line.startswith("\\"):
            continue
        if patch_line.startswith("+"):
            if not patch_line.startswith("+++"):
                lines.add(new_line)
            new_line += 1
        elif patch_line.startswith("-"):
            continue
        else:
            new_line += 1
    return lines


def changed_audited_lines(pr_number: int) -> dict[Path, set[int]]:
    repo = require_env("GITHUB_REPOSITORY")
    files = github_json(f"/repos/{repo}/pulls/{pr_number}/files?per_page=100")
    if not isinstance(files, list):
        raise TypeError(
            f"GitHub API returned a non-list file payload for PR #{pr_number}"
        )

    changed: dict[Path, set[int]] = {}
    for item in files:
        if not isinstance(item, dict):
            continue
        path = str(item.get("filename") or "")
        status = str(item.get("status") or "")
        patch = item.get("patch")
        if (
            status == "removed"
            or not is_audited_path(path)
            or not isinstance(patch, str)
        ):
            continue
        line_numbers = added_lines_from_patch(patch)
        if line_numbers:
            changed[Path(path)] = line_numbers
    return changed


def is_external_github_action(spec: str) -> bool:
    if spec.startswith(("./", "../", "docker://")):
        return False
    if "@" not in spec or "${{" in spec:
        return False
    action_path, _ref = spec.rsplit("@", 1)
    parts = action_path.split("/")
    if len(parts) < 2:
        return False
    owner, repo = parts[0], parts[1]
    return not (not owner or not repo or owner.startswith(".") or repo.startswith("."))


def resolve_action_ref(spec: str) -> tuple[str, str] | None:
    action_path, ref = spec.rsplit("@", 1)
    if FULL_SHA_RE.fullmatch(ref):
        return None

    parts = action_path.split("/")
    owner, repo = parts[0], parts[1]
    remote = f"https://github.com/{owner}/{repo}.git"
    candidates = [
        f"refs/tags/{ref}^{{}}",
        f"refs/tags/{ref}",
        f"refs/heads/{ref}",
        ref,
    ]
    for candidate in candidates:
        try:
            output = run(["git", "ls-remote", remote, candidate], capture=True)
        except subprocess.CalledProcessError:
            continue
        for line in output.splitlines():
            sha = line.split("\t", 1)[0].strip()
            if FULL_SHA_RE.fullmatch(sha):
                return f"{action_path}@{sha}", ref
    raise RuntimeError(f"could not resolve {spec!r} to a commit SHA")


def rewrite_line(line: str) -> tuple[str, bool]:
    match = USES_RE.match(line.rstrip("\n"))
    if not match:
        return line, False

    spec = match.group("spec")
    if not is_external_github_action(spec):
        return line, False

    resolved = resolve_action_ref(spec)
    if resolved is None:
        return line, False

    pinned_spec, ref = resolved
    quote = match.group("quote")
    replacement = f"{match.group('indent')}{quote}{pinned_spec}{quote} # {ref}\n"
    return replacement, replacement != line


def rewrite_file(path: Path, changed_lines: set[int]) -> bool:
    original = path.read_text(encoding="utf-8").splitlines(keepends=True)
    changed = False
    rewritten: list[str] = []
    for line_number, line in enumerate(original, start=1):
        if line_number not in changed_lines:
            rewritten.append(line)
            continue
        new_line, line_changed = rewrite_line(line)
        rewritten.append(new_line)
        changed = changed or line_changed
    if changed:
        path.write_text("".join(rewritten), encoding="utf-8")
        print(f"Rewrote action refs in {path}")
    return changed


def rewrite_files(files_to_lines: dict[Path, set[int]]) -> bool:
    changed = False
    for path, changed_lines in files_to_lines.items():
        if not path.is_file():
            print(f"Skipping missing audited file: {path}")
            continue
        changed = rewrite_file(path, changed_lines) or changed
    return changed


def push_changes(head_ref: str) -> None:
    repo = require_env("GITHUB_REPOSITORY")
    token = require_env("GH_TOKEN")

    status = run(["git", "status", "--porcelain"], capture=True)
    if not status.strip():
        print("No action refs needed pinning.")
        return

    run(["git", "config", "user.name", "aiter-ci[bot]"])
    run(["git", "config", "user.email", "aiter-ci[bot]@users.noreply.github.com"])
    run(["git", "add", "-u"])
    staged = run(["git", "diff", "--cached", "--name-only"], capture=True)
    if not staged.strip():
        print("No audited files changed after rewrite.")
        return

    run(["git", "commit", "-m", COMMIT_MESSAGE])
    remote = f"https://x-access-token:{token}@github.com/{repo}.git"
    run(["git", "push", remote, f"HEAD:refs/heads/{head_ref}"])
    print(f"Pushed pinned action refs to {head_ref}.")


def process_pr(pr: DependabotPR) -> None:
    print(f"Processing Dependabot PR #{pr.number} on branch {pr.head_ref}")
    files_to_lines = changed_audited_lines(pr.number)
    if not files_to_lines:
        print(f"PR #{pr.number} has no changed GitHub Actions refs to pin.")
        return
    checkout_pr_branch(pr.head_ref)
    verify_checked_out_head(pr.head_sha)
    rewrite_files(files_to_lines)
    push_changes(pr.head_ref)


def main() -> int:
    candidates = list_dependabot_prs()
    if not candidates:
        print("No same-repository Dependabot PRs to process.")
        return 0
    for pr in candidates:
        process_pr(pr)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
