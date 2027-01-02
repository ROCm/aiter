#!/usr/bin/env bash
# Step 0 of the review-pr skill, run once per review: fetch a PR and write every artifact
# the finders' steps read.
#
# usage: fetch.sh <PR|owner/repo#N>
# Everything it prints is meant to be read. It ends by printing the scratch dir; every later
# step of the skill names artifacts inside it.

set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/_fetch_lib.sh"   # merge_base_diff, attr_source, applies_check, ...
# The skill's Python is 3.10 or later: said here, before anything is written.
python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' || {
  echo "review-pr needs Python 3.10 or later as python3" >&2; exit 1; }
# And git 2.43 or later: every attribute-sensitive git call passes --attr-source (git_attr,
# _scope.git_at), which git 2.40 rejects, and 2.43 is the oldest git this was run on. An older git would fail with the run half written.
python3 - "$(git --version)" <<'PY' || { echo "review-pr needs git 2.43 or later ($(git --version))" >&2; exit 1; }
import re, sys
m = re.search(r"(\d+)\.(\d+)", sys.argv[1])
sys.exit(not m or (int(m[1]), int(m[2])) < (2, 43))
PY

# Per-invocation scratch dir, so two reviews running at once never share a pr.diff. The
# caller may make it and name it (REVIEW_WORK, an empty directory it just made: SKILL.md
# Step 0), so it knows where the run is without reading this script's output; else it is
# made here. One fetch per WORK: a WORK holding anything is a run already fetched, which a
# second finder reads and never fetches into again (that would remake every finder's
# steps.json and the merge-target worktree).
if [ -n "${REVIEW_WORK:-}" ]; then
  WORK="$REVIEW_WORK"
  [ -d "$WORK" ] || { echo "REVIEW_WORK=$WORK is not a directory" >&2; exit 1; }
  # `--`: a name starting with `-` is a directory, not an option; a listing that fails
  # stops the run rather than reading as empty.
  entries=$(ls -A -- "$WORK") || exit 1
  [ -z "$entries" ] || {
    # A fetch's last act is artifacts.txt (below): a run without it was cut short.
    if [ -f "$WORK/review-pr.run" ] && [ ! -f "$WORK/artifacts.txt" ]; then
      why="a fetch that did not finish (no artifacts.txt): nothing in it can be used"
    else
      why="a run already fetched, or a directory that is not a run"
    fi
    echo "REVIEW_WORK=$WORK is not empty: $why -- make a new, empty directory for a" \
      "new run (SKILL.md Step 0)" >&2
    exit 1
  }
else
  WORK=$(mktemp -d "${TMPDIR:-/tmp}/review-pr-XXXXXX")
fi
# This directory is a run's from here on (_panel.RUN_MARK, which _panel.py's every
# subcommand requires and no seat copies), before anything else is written into it. That
# the fetch finished is artifacts.txt's to say, written last (below).
: > "$WORK/review-pr.run"
# The repository reviewed is the one this is run in; the skill's code is this script's
# own checkout (a skill linked or installed elsewhere runs its own helpers, never the
# reviewed checkout's), as render.sh and the Python helpers resolve themselves.
PROJECT_ROOT=$(git rev-parse --show-toplevel) || {
  echo "review-pr must run inside the repository it reviews" >&2
  exit 1
}
# Run from anywhere inside the repository: every path the caller gave relative to where
# it stands (REVIEW_WORK, this script's own) is made absolute first, then everything below
# runs from the top level. `CDPATH=`: a relative name is the caller's directory, never one
# CDPATH finds (whose `cd` would also print it into the result).
WORK=$(CDPATH='' cd -- "$WORK" && pwd)
SKILLS_ROOT=$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$PROJECT_ROOT"

PR=$1  # PR number from skill argument
# ROCm/aiter, or the repository a PR given as owner/repo#N names (the selftest's local
# "GitHub", _livefetch_test.sh).
REPO=ROCm/aiter
case "$1" in
  */*#*)
    REPO="${1%#*}"
    PR="${1##*#}"
    ;;
esac

# Every git fetch below names this URL, never the remote called `origin`: a clone whose
# origin is a fork resolves `origin refs/pull/N/head` against the fork's pull refs.
REPO_URL="https://github.com/$REPO"

# Full metadata. The reviews are not here: GraphQL's pages are their one record
# (pr_reviews, reviews.jsonl), with the link `gh pr view` does not give.
gh pr view "$PR" --repo "$REPO" \
  --json title,body,number,labels,files,author,comments,baseRefName,baseRefOid,headRefOid,state \
  > "$WORK/pr_meta.json"

# A review is of an open PR: GitHub keeps no record of a merged or closed PR as it stood
# (its comments, body, labels, CI and base go on changing after), so no run can read one
# without what came after it.
STATE=$(json_at "$WORK/pr_meta.json" state)
[ "$STATE" = OPEN ] || {
  echo "PR #$PR is $STATE: review-pr reviews an open PR, as it stands" >&2; exit 1; }

# The reviews (reviews.jsonl) and the inline comments (review_comments.json): pr_reviews.
pr_reviews

# The merge target: the base branch's tip (base_tip), into base_head.txt, the one commit
# every later step names as the base.
BASE_SHA=$(base_tip) && grep -qE '^[0-9a-f]{40}$' <<<"$BASE_SHA" || {
  echo "the base branch's tip of PR #$PR could not be read (gh above says why)" >&2
  exit 1; }
echo "$BASE_SHA" > "$WORK/base_head.txt"

# Linked issue: the one GitHub itself links as closed by this PR (closingIssuesReferences),
# not a pattern over the body; none when GitHub links none.
linked_issue > "$WORK/pr_issue.json" || {
  echo "the PR's linked issue could not be read (gh above says why)" >&2; exit 1; }
[ -s "$WORK/pr_issue.json" ] || rm -f "$WORK/pr_issue.json"

# Every review and comment already on the PR, each whole (top-level here, the inline ones
# below), headed by its author and its GitHub id: comments.txt, which the finders read
# (and each reader's seat holds a copy of, as of every fact). A finding restating one
# names it by that id (`raised_by`), so none is cut. The reviews are reviews.jsonl's
# (_scope.top_level_lines), the record the round is counted from and the card links.
python3 "$SKILLS_ROOT/review-pr/_scope.py" comments "$WORK" > "$WORK/comments.txt"

# The head, defined once here so every later step names the same commit.
HEAD_SHA=$(json_at "$WORK/pr_meta.json" headRefOid)

# Every commit the round reads (_scope.round_commits), fetched by its sha: the PR's ref
# may have moved past the metadata's head, and the last reviewed head is the old end of
# this round's range-diff. One GitHub no longer has is gone (has_commit: 1), which the
# round reads (_scope); one that could not be fetched stops the fetch.
COMMITS=$(python3 "$SKILLS_ROOT/review-pr/_scope.py" commits "$WORK")
printf '%s\n' "$COMMITS" \
  | while IFS= read -r oid; do
      rc=0; has_commit "$oid" || rc=$?
      [ "$rc" -ne 2 ] || {
        echo "commit $oid could not be fetched, and GitHub may hold it" >&2; exit 1; }
    done
# pr.diff: git's, from the merge base to the head (merge_base_diff); GitHub's diff stops at
# 20000 lines, git's has no cap.
merge_base_diff
python3 "$SKILLS_ROOT/review-pr/_scope.py" record "$WORK" "$PROJECT_ROOT"
# The head's CI runs (ci/runs.json) and each failed run's failed-step log (ci/failed-<id>.log,
# its last 200 kB), for K5, so the finders and each reader's seat (_panel.py seat) read them
# without gh.
# The failed runs are those of runs.json itself that ran and failed (failure, timed_out),
# the steps --log-failed prints. An action_required run (awaiting a maintainer's approval)
# and a startup_failure run never started: they have no jobs and GitHub no log for them.
# gh's own error, when it gives no log, is the log's text: `failed to get run log: HTTP
# 410` (Gone) is a log GitHub no longer keeps, `failed to get run log: log not found`
# (404) one it does not have, anything else a fetch that failed (SKILL.md Step 1).
# A run's conclusion is the workflow's alone: one whose every job was skipped concludes
# success. So every job at the head, from one paginated call, as GitHub gives them
# (ci/check_runs.json: the check-runs pages, each job its name, head_sha, status and
# conclusion), is what K5 reads; runs.json names each run's headSha too.
mkdir -p "$WORK/ci"
if gh run list --repo "$REPO" --commit "$HEAD_SHA" --limit 100 \
     --json databaseId,headSha,workflowName,name,status,conclusion,url > "$WORK/ci/runs.json"; then
  python3 -c '
import json, sys
for run in json.load(open(sys.argv[1])):
    if run.get("conclusion") in ("failure", "timed_out"):
        print(run["databaseId"])' "$WORK/ci/runs.json" | while IFS= read -r id; do
      gh run view "$id" --repo "$REPO" --log-failed 2>&1 | tail -c 200000 > "$WORK/ci/failed-$id.log" || true
    done
else
  # A fetch without the head's CI is no fetch that finished: every run a finder cites
  # would be refused, and the card could only say NOT RUN of a PR that ran.
  echo "the head's CI runs could not be listed (gh above says why): fetch again" >&2
  exit 1
fi
gh api --paginate --slurp "repos/$REPO/commits/$HEAD_SHA/check-runs?per_page=100" \
  > "$WORK/ci/check_runs.json" || {
  echo "the head's jobs could not be listed (gh above says why): fetch again" >&2
  exit 1
}
# Each job at the head that failed, timed out or was cancelled and carries annotations
# gets them (ci/annotations-<job id>.json, GitHub's list as returned): a runner that lost
# communication with the server, a job cancelled by a newer push or a shutdown signal is
# said there and nowhere in a log, and K5 tells such an infrastructure failure from the
# PR's own. One GitHub refuses leaves no file: the job reads as its conclusion alone.
python3 -c '
import json, sys
for page in json.load(open(sys.argv[1])):
    for job in page.get("check_runs") or ():
        count = (job.get("output") or {}).get("annotations_count") or 0
        if job.get("conclusion") in ("failure", "timed_out", "cancelled") and count:
            print(job["id"])' "$WORK/ci/check_runs.json" | while IFS= read -r id; do
    gh api "repos/$REPO/check-runs/$id/annotations?per_page=100" \
      > "$WORK/ci/annotations-$id.json.part" 2>/dev/null \
      && mv "$WORK/ci/annotations-$id.json.part" "$WORK/ci/annotations-$id.json" \
      || rm -f "$WORK/ci/annotations-$id.json.part"
  done

# Whether this PR needs runtime evidence at all, and what could carry it: validation.txt and
# validation_requirement.json, from scope.json's files by _aiter_triage.kind, the one classifier.
python3 "$SKILLS_ROOT/review-pr/triage.py" validation "$WORK/scope.json" \
  "$WORK/validation_requirement.json" | tee "$WORK/validation.txt"

# Inline review comments (line-level code comments — often more specific than top-level).
inline_comments

# How a finding can be confirmed on this repo, so an action clause can name a check
# instead of ending at "worth checking": aiter's own skills, with the trap each
# documents. Into how_to_confirm.txt.
cat > "$WORK/how_to_confirm.txt" <<'CONFIRM'
[HOW TO CONFIRM A FINDING] aiter's own skills, with the trap each documents:
  a kernel's correctness or speed  -> .claude/skills/validate-kernel-pr
      Base and head back to back on one locked GPU, at the shapes the PR touches;
      a head-only number reproduces the PR's own comparison and cannot show a
      regression.
  an op test failing in CI         -> .claude/skills/aiter-test-failure-analysis
      A shard's failure is read per test file and per GPU arch; the shard number is
      reassigned every run and identifies nothing.
  a new or changed op test         -> .claude/skills/aiter-op-test
      CI runs op_tests/test_*.py and tests/test_*.py at the top level,
      op_tests/triton_tests/** and what split_tests.sh lists, and
      op_tests/multigpu_tests/** with the ci:multi-gpu label; nothing else (REVIEW.md).
  a FlyDSL kernel                  -> .claude/skills/flydsl-kernel-authoring
      Compile and launch are one call; a compile-only check does not run the kernel.
  a tuned-config row               -> .claude/skills/aiter-config-shape
Name the relevant one in the action clause of any finding whose impact was reasoned
about rather than observed. Do not run them here -- this review does not execute code.
CONFIRM

# The PR's head images under $WORK, git's checkout of the head tree (head_images): the
# agents read them there (an ADDED file is in no other tree), never $PROJECT_ROOT's
# working tree, which differs from machine to machine.
head_images


# Whether the PR still merges into the branch it targets. Its merge drivers are the merge
# base's (attr_source, git_attr).
attr_source
applies_check | tee "$WORK/applies.txt"

# Which rule families the PR's files trigger, those rules' bodies, and the imports it
# adds resolved in the merged tree (triage_artifacts).
triage_artifacts

# A review's merge target whose directory is gone (its WORK deleted) leaves a locked
# record git never prunes: unlock it, and git's own prune expires it. Each was added
# locked with the reason `review-pr` (below), so git's record names them, wherever their
# WORK was. A merge target still on disk is a run someone may still read -- this
# repository's other sessions' among them -- and is theirs to delete, never this fetch's.
# Every worktree call is git_pinned's: an inherited GIT_DIR (git sets one in hooks) would
# list, unlock or add worktrees of another repository.
git_pinned worktree list --porcelain -z 2>/dev/null \
  | python3 -c '
import sys
# Each record is its NUL-ended lines, an empty one between records (git-worktree(1)).
for rec in sys.stdin.buffer.read().split(b"\0\0"):
    lines = rec.split(b"\0")
    if b"locked review-pr" in lines and lines[0].startswith(b"worktree "):
        sys.stdout.buffer.write(lines[0][len(b"worktree "):] + b"\0")
' \
  | while IFS= read -r -d '' w; do
      # `if`, not an `&&` chain: a worktree still there must not end the loop non-zero.
      if [ ! -d "$w" ]; then
        git_pinned worktree unlock "$w" >/dev/null 2>&1 || true
      fi
    done || true
# The tree that decides a finding's premise about base code, at BASE_SHA.
TARGET_WT="$WORK/merge-target"
if git_pinned worktree add --lock --reason review-pr --detach \
  "$TARGET_WT" "$BASE_SHA" >/dev/null 2>&1; then
  echo "MERGE TARGET: $TARGET_WT (checked out at $BASE_SHA, the base branch's tip)" \
    | tee "$WORK/merge_target.txt"
  echo "  read base files from there, or: git show $BASE_SHA:<path>" \
    | tee -a "$WORK/merge_target.txt"
else
  echo "MERGE TARGET: unavailable ($BASE_SHA, the base branch's tip) -- use git show $BASE_SHA:<path>" \
    | tee "$WORK/merge_target.txt"
fi
# Every finder's directory (_panel.FINDERS), each with steps.json holding every key and
# entry union asks for, empty (_panel.make_finders, which never remakes one).
python3 "$SKILLS_ROOT/review-pr/_panel.py" skeleton "$WORK"

echo
echo "WORK=$WORK"
# Last: artifacts.txt, the run's facts -- every file this fetch wrote, listed from what
# is there, not by hand (_panel.facts_of) -- written whole, so a run holding it is a
# fetch that finished (_panel.is_fetched).
python3 "$SKILLS_ROOT/review-pr/_panel.py" artifacts "$WORK"
