#!/usr/bin/env bash

# Decide whether expensive PR CI should run under a review gate.
# Non-PR events keep their existing behavior. For PR events, this reports
# whether GitHub says the PR's current aggregate review decision is APPROVED.
# Dismissed or superseded reviews must not authorize unrelated heavy CI
# workflows. Labels can select test tiers in workflow conditions, but they do
# not authorize GPU-heavy CI by themselves.

set -euo pipefail

OUTPUT_FILE="${GITHUB_OUTPUT:?GITHUB_OUTPUT is required}"
SUMMARY_FILE="${GITHUB_STEP_SUMMARY:-}"
EVENT_NAME="${GITHUB_EVENT_NAME:-}"
EVENT_PATH="${GITHUB_EVENT_PATH:-}"
REPO="${GITHUB_REPOSITORY:-}"

check_relevant_paths() {
  if [ -z "${CI_GATE_PATHS_IGNORE:-}" ]; then
    return 0
  fi

  local changed_files filter_result
  if ! changed_files="$(gh api --paginate "repos/${REPO}/pulls/${PR_NUMBER}/files" --jq '.[].filename')"; then
    echo "Failed to query PR changed files; skipping heavy CI."
    emit_decision "false" "files-query-failed"
    exit 0
  fi

  if ! filter_result="$(
    CHANGED_FILES="${changed_files}" python3 - <<'PY'
import fnmatch
import os
import sys

files = [line.strip() for line in os.environ["CHANGED_FILES"].splitlines() if line.strip()]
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

emit_decision() {
  local should_run="$1"
  local reason="$2"
  local review_decision="${3:-}"

  {
    echo "should_run=${should_run}"
    echo "reason=${reason}"
    echo "review_decision=${review_decision}"
  } >> "${OUTPUT_FILE}"

  echo "Heavy CI gate decision: should_run=${should_run} reason=${reason}"
  if [ -n "${review_decision}" ]; then
    echo "Review decision: ${review_decision}"
  fi

  if [ -n "${SUMMARY_FILE}" ]; then
    {
      echo "### Heavy CI gate"
      echo "- Decision: \`${should_run}\`"
      echo "- Reason: \`${reason}\`"
      if [ -n "${review_decision}" ]; then
        echo "- Review decision: \`${review_decision}\`"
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

if ! REVIEW_DECISION="$(
  gh api graphql \
    -f owner="${OWNER}" \
    -f name="${NAME}" \
    -F number="${PR_NUMBER}" \
    -f query='query($owner: String!, $name: String!, $number: Int!) {
      repository(owner: $owner, name: $name) {
        pullRequest(number: $number) {
          reviewDecision
        }
      }
    }' \
    --jq '.data.repository.pullRequest.reviewDecision // ""'
)"; then
  echo "Failed to query the current PR review decision; skipping heavy CI."
  emit_decision "false" "review-query-failed"
  exit 0
fi

case "${REVIEW_DECISION}" in
  APPROVED)
    emit_decision "true" "current-approval" "${REVIEW_DECISION}"
    ;;
  CHANGES_REQUESTED)
    emit_decision "false" "changes-requested" "${REVIEW_DECISION}"
    ;;
  *)
    emit_decision "false" "not-approved" "${REVIEW_DECISION}"
    ;;
esac
