#!/usr/bin/env bash

# Decide whether expensive PR CI should run under a review gate.
# Non-PR events keep their existing behavior. For PR events, this reports
# whether the PR's current head has a valid approval from someone other than
# the PR author. Dismissed, stale, or superseded reviews must not authorize
# unrelated heavy CI workflows. Labels can select test tiers in workflow
# conditions, but they do not authorize GPU-heavy CI by themselves.

set -euo pipefail

OUTPUT_FILE="${GITHUB_OUTPUT:?GITHUB_OUTPUT is required}"
SUMMARY_FILE="${GITHUB_STEP_SUMMARY:-}"
EVENT_NAME="${GITHUB_EVENT_NAME:-}"
EVENT_PATH="${GITHUB_EVENT_PATH:-}"
REPO="${GITHUB_REPOSITORY:-}"
RUN_ID="${GITHUB_RUN_ID:-}"
WORKFLOW_NAME="${GITHUB_WORKFLOW:-}"

check_relevant_paths() {
  if [ -z "${CI_GATE_PATHS_IGNORE:-}" ]; then
    return 0
  fi

  local changed_files filter_result
  if ! changed_files="$(gh api --paginate "repos/${REPO}/pulls/${PR_NUMBER}/files" --jq '.[] | .filename, (.previous_filename // empty)')"; then
    echo "Failed to query PR changed files; skipping heavy CI."
    emit_decision "false" "files-query-failed"
    exit 0
  fi

  if ! filter_result="$(
    CHANGED_FILES="${changed_files}" python3 - <<'PY'
import fnmatch
import os
import sys

files = []
seen = set()
for line in os.environ["CHANGED_FILES"].splitlines():
    path = line.strip()
    if path and path not in seen:
        seen.add(path)
        files.append(path)
patterns = [
    line.strip()
    for line in os.environ.get("CI_GATE_PATHS_IGNORE", "").splitlines()
    if line.strip()
]

def matches(pattern, path):
    if pattern == "**/*.md":
        return path.endswith(".md")
    if pattern.endswith("/**"):
        prefix = pattern[:-3].rstrip("/")
        return path == prefix or path.startswith(prefix + "/")
    return fnmatch.fnmatchcase(path, pattern)

relevant = [
    path
    for path in files
    if not any(matches(pattern, path) for pattern in patterns)
]

print(f"Changed files: {len(files)}; relevant files for this workflow: {len(relevant)}")
for path in relevant[:20]:
    print(f"  relevant: {path}")
if len(relevant) > 20:
    print(f"  ... {len(relevant) - 20} more relevant file(s)")

sys.exit(0 if relevant else 1)
PY
  )"; then
    echo "${filter_result}"
    emit_decision "false" "ignored-paths-only"
    exit 0
  fi

  echo "${filter_result}"
}

heavy_ci_already_running_or_finished() {
  if [ "${EVENT_NAME}" != "pull_request_review" ]; then
    return 1
  fi
  if [ -z "${CI_GATE_DUPLICATE_JOB_PATTERNS:-}" ] || [ -z "${CURRENT_HEAD_SHA:-}" ] || [ -z "${WORKFLOW_NAME}" ]; then
    return 1
  fi

  local candidate_runs
  if ! candidate_runs="$(gh api --paginate "repos/${OWNER}/${NAME}/actions/runs?head_sha=${CURRENT_HEAD_SHA}&per_page=100" --jq '.workflow_runs[] | {id: .id, name: .name, event: .event, status: .status, conclusion: .conclusion} | @json')"; then
    echo "Failed to query workflow runs for duplicate heavy CI detection; continuing with this run."
    return 1
  fi

  local run_ids
  if ! run_ids="$(
    CANDIDATE_RUNS="${candidate_runs}" CURRENT_RUN_ID="${RUN_ID}" WORKFLOW_NAME="${WORKFLOW_NAME}" python3 - <<'PY'
import json
import os
import sys

current_run_id = os.environ.get("CURRENT_RUN_ID", "")
workflow_name = os.environ.get("WORKFLOW_NAME", "")

for raw in os.environ.get("CANDIDATE_RUNS", "").splitlines():
    if not raw.strip():
        continue
    try:
        run = json.loads(raw)
    except json.JSONDecodeError:
        sys.exit(1)

    run_id = str(run.get("id") or "")
    if not run_id or run_id == current_run_id:
        continue
    if run.get("name") != workflow_name:
        continue
    if run.get("event") not in {"pull_request", "pull_request_review"}:
        continue
    if run.get("status") not in {"queued", "in_progress", "completed"}:
        continue
    print(run_id)
PY
  )"; then
    echo "Failed to evaluate workflow runs for duplicate heavy CI detection; continuing with this run."
    return 1
  fi

  if [ -z "${run_ids}" ]; then
    return 1
  fi

  local run_id jobs_result matching_job
  while IFS= read -r run_id; do
    [ -n "${run_id}" ] || continue
    if ! jobs_result="$(gh api --paginate "repos/${OWNER}/${NAME}/actions/runs/${run_id}/jobs?per_page=100" --jq '.jobs[] | {name: .name, status: .status, conclusion: .conclusion} | @json')"; then
      echo "Failed to query jobs for workflow run ${run_id}; continuing with this run."
      continue
    fi

    if matching_job="$(HEAVY_JOBS="${jobs_result}" CI_GATE_DUPLICATE_JOB_PATTERNS="${CI_GATE_DUPLICATE_JOB_PATTERNS}" python3 - <<'PY'
import json
import os
import sys

patterns = [
    pattern.strip()
    for pattern in os.environ.get("CI_GATE_DUPLICATE_JOB_PATTERNS", "").splitlines()
    if pattern.strip()
]

for raw in os.environ.get("HEAVY_JOBS", "").splitlines():
    if not raw.strip():
        continue
    job = json.loads(raw)
    name = job.get("name") or ""
    if not any(pattern in name for pattern in patterns):
        continue

    status = job.get("status")
    conclusion = job.get("conclusion")
    if status in {"queued", "in_progress"}:
        print(name)
        sys.exit(0)
    if conclusion in {"success", "failure"}:
        print(name)
        sys.exit(0)

sys.exit(1)
PY
    )"; then
      echo "Heavy CI already exists for this head in workflow run ${run_id} (${matching_job}); skipping duplicate approval-triggered run."
      return 0
    fi
  done <<< "${run_ids}"

  return 1
}

emit_decision() {
  local should_run="$1"
  local reason="$2"
  local review_decision="${3:-}"
  local approval_count="${4:-}"
  local changes_requested_count="${5:-}"

  {
    echo "should_run=${should_run}"
    echo "reason=${reason}"
    echo "review_decision=${review_decision}"
    echo "approval_count=${approval_count}"
    echo "changes_requested_count=${changes_requested_count}"
  } >> "${OUTPUT_FILE}"

  echo "Heavy CI gate decision: should_run=${should_run} reason=${reason}"
  if [ -n "${review_decision}" ]; then
    echo "Review decision: ${review_decision}"
  fi
  if [ -n "${approval_count}" ]; then
    echo "Current-head approvals: ${approval_count}"
  fi
  if [ -n "${changes_requested_count}" ]; then
    echo "Current-head changes requested: ${changes_requested_count}"
  fi

  if [ -n "${SUMMARY_FILE}" ]; then
    {
      echo "### Heavy CI gate"
      echo "- Decision: \`${should_run}\`"
      echo "- Reason: \`${reason}\`"
      if [ -n "${review_decision}" ]; then
        echo "- Review decision: \`${review_decision}\`"
      fi
      if [ -n "${approval_count}" ]; then
        echo "- Current-head approvals: \`${approval_count}\`"
      fi
      if [ -n "${changes_requested_count}" ]; then
        echo "- Current-head changes requested: \`${changes_requested_count}\`"
      fi
    } >> "${SUMMARY_FILE}"
  fi
}

case "${EVENT_NAME}" in
  pull_request|pull_request_target|pull_request_review) ;;
  *)
    emit_decision "true" "non-pull-request-event"
    exit 0
    ;;
esac

if [ -z "${EVENT_PATH}" ] || [ ! -f "${EVENT_PATH}" ]; then
  emit_decision "false" "missing-event-payload"
  exit 0
fi

ACTION="$(jq -r '.action // ""' "${EVENT_PATH}")"
PR_NUMBER="$(jq -r '.pull_request.number // empty' "${EVENT_PATH}")"
IS_DRAFT="$(jq -r '.pull_request.draft // false' "${EVENT_PATH}")"
BASE_REF="$(jq -r '.pull_request.base.ref // ""' "${EVENT_PATH}")"
EVENT_HEAD_SHA="$(jq -r '.pull_request.head.sha // ""' "${EVENT_PATH}")"

if [ "${BASE_REF}" != "main" ]; then
  emit_decision "false" "non-main-base-branch"
  exit 0
fi

if [ "${EVENT_NAME}" = "pull_request_review" ]; then
  REVIEW_STATE="$(jq -r '.review.state // ""' "${EVENT_PATH}")"
  if [ "${ACTION}" != "submitted" ] || [ "${REVIEW_STATE}" != "approved" ]; then
    emit_decision "false" "review-not-approved-event"
    exit 0
  fi
fi

if [ "${ACTION}" = "closed" ]; then
  emit_decision "false" "pull-request-closed"
  exit 0
fi

if [ -z "${PR_NUMBER}" ] || [ -z "${REPO}" ]; then
  emit_decision "false" "missing-pr-context"
  exit 0
fi

OWNER="${REPO%%/*}"
NAME="${REPO#*/}"

if [ "${IS_DRAFT}" = "true" ]; then
  emit_decision "false" "draft-pull-request"
  exit 0
fi

check_relevant_paths

if ! PR_INFO="$(gh api "repos/${OWNER}/${NAME}/pulls/${PR_NUMBER}" --jq '[.head.sha, .user.login] | @tsv')"; then
  echo "Failed to query the current PR metadata; skipping heavy CI."
  emit_decision "false" "review-query-failed"
  exit 0
fi

read -r LIVE_HEAD_SHA PR_AUTHOR <<< "${PR_INFO}"
CURRENT_HEAD_SHA="${LIVE_HEAD_SHA:-${EVENT_HEAD_SHA}}"

if [ -n "${EVENT_HEAD_SHA}" ] && [ -n "${LIVE_HEAD_SHA}" ] && [ "${EVENT_HEAD_SHA}" != "${LIVE_HEAD_SHA}" ]; then
  echo "Event head SHA ${EVENT_HEAD_SHA} is stale; current PR head is ${LIVE_HEAD_SHA}."
  emit_decision "false" "stale-head"
  exit 0
fi

if ! REVIEWS_JSONL="$(gh api --paginate "repos/${OWNER}/${NAME}/pulls/${PR_NUMBER}/reviews" --jq '.[] | {state: .state, author: .user.login, commit_id: .commit_id, submitted_at: .submitted_at, id: .id} | @json')"; then
  echo "Failed to query the current PR reviews; skipping heavy CI."
  emit_decision "false" "review-query-failed"
  exit 0
fi

if ! REVIEW_RESULT="$(
  CURRENT_HEAD_SHA="${CURRENT_HEAD_SHA}" PR_AUTHOR="${PR_AUTHOR}" REVIEWS_JSONL="${REVIEWS_JSONL}" python3 - <<'PY'
import json
import os
import sys

current_head = os.environ.get("CURRENT_HEAD_SHA", "")
pr_author = os.environ.get("PR_AUTHOR", "")
latest_terminal_state = {}

for raw in os.environ.get("REVIEWS_JSONL", "").splitlines():
    if not raw.strip():
        continue
    try:
        review = json.loads(raw)
    except json.JSONDecodeError:
        print("error=invalid-review-json")
        sys.exit(1)

    if review.get("commit_id") != current_head:
        continue

    state = (review.get("state") or "").upper()
    if state not in {"APPROVED", "CHANGES_REQUESTED", "DISMISSED"}:
        continue

    author = review.get("author") or ""
    if not author:
        continue

    latest_terminal_state[author] = state

approvals = sorted(
    author
    for author, state in latest_terminal_state.items()
    if state == "APPROVED" and author != pr_author
)
changes_requested = sorted(
    author
    for author, state in latest_terminal_state.items()
    if state == "CHANGES_REQUESTED" and author != pr_author
)
self_approvals = sorted(
    author
    for author, state in latest_terminal_state.items()
    if state == "APPROVED" and author == pr_author
)

if changes_requested:
    decision = "CHANGES_REQUESTED"
elif approvals:
    decision = "APPROVED"
else:
    decision = "REVIEW_REQUIRED"

print(f"review_decision={decision}")
print(f"approval_count={len(approvals)}")
print(f"changes_requested_count={len(changes_requested)}")
print(f"self_approval_count={len(self_approvals)}")
PY
)"; then
  echo "Failed to evaluate the current PR reviews; skipping heavy CI."
  emit_decision "false" "review-query-failed"
  exit 0
fi

REVIEW_DECISION=""
APPROVAL_COUNT=""
CHANGES_REQUESTED_COUNT=""
while IFS='=' read -r key value; do
  case "${key}" in
    review_decision) REVIEW_DECISION="${value}" ;;
    approval_count) APPROVAL_COUNT="${value}" ;;
    changes_requested_count) CHANGES_REQUESTED_COUNT="${value}" ;;
  esac
done <<< "${REVIEW_RESULT}"

case "${REVIEW_DECISION}" in
  APPROVED)
    if heavy_ci_already_running_or_finished; then
      emit_decision "false" "existing-heavy-ci-run" "${REVIEW_DECISION}" "${APPROVAL_COUNT}" "${CHANGES_REQUESTED_COUNT}"
      exit 0
    fi
    emit_decision "true" "current-approval" "${REVIEW_DECISION}" "${APPROVAL_COUNT}" "${CHANGES_REQUESTED_COUNT}"
    ;;
  CHANGES_REQUESTED)
    emit_decision "false" "changes-requested" "${REVIEW_DECISION}" "${APPROVAL_COUNT}" "${CHANGES_REQUESTED_COUNT}"
    ;;
  *)
    emit_decision "false" "not-approved" "${REVIEW_DECISION}" "${APPROVAL_COUNT}" "${CHANGES_REQUESTED_COUNT}"
    ;;
esac
