#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# A live review's fetch.sh, run for real in a git repository of its own, against a
# "GitHub" that is a local repository (git's url.<base>.insteadOf) and a gh stub:
#   - pr.diff is git's diff from the merge base to the head (merge_base_diff), so a PR
#     over GitHub's 20000-line diff cap is fetched whole and the run goes on; gh is
#     never asked for a diff;
#   - the head is the metadata's, fetched by its sha when the PR's ref has moved off it;
#   - a failed or timed-out run of runs.json gets its failed-step log, and a `gh run
#     view` that fails leaves gh's own error text in that run's log, never an empty
#     file; a cancelled or green run gets none, nor does a run that never started
#     (action_required, awaiting a maintainer's approval, or startup_failure): it has no
#     jobs, so gh has no log for it;
#   - it runs from a subdirectory of the repository, with a relative REVIEW_WORK.
# Exit 0 when every case holds.
set -uo pipefail
S="$(cd "$1" && pwd)"; T=$(mktemp -d)
g() { git -C "$1" -c user.name=t -c user.email=t@t "${@:2}"; }
O="$T/origin"; mkdir -p "$O"; g "$O" init -q -b main
echo base > "$O/a.txt"; g "$O" add -A; g "$O" commit -q -m base; FORK=$(g "$O" rev-parse HEAD)
g "$O" checkout -q -b pr
LINES=20500
seq 1 "$LINES" > "$O/big.txt"; g "$O" add -A; g "$O" commit -q -m big; HEAD=$(g "$O" rev-parse HEAD)
# The PR was force-pushed after its metadata was read: its ref names a commit that does
# not hold the metadata's head, which is fetched by its sha (as GitHub serves one).
g "$O" checkout -q -b pushed "$FORK"; echo later > "$O/c.txt"; g "$O" add -A; g "$O" commit -q -m later
g "$O" update-ref refs/pull/1/head "$(g "$O" rev-parse HEAD)"; g "$O" checkout -q main
# The base branch moved on past the fork: its tip (the metadata's baseRefOid) is not the
# merge base, and a diff from the tip would carry main's own change, reversed.
echo moved > "$O/a.txt"; g "$O" commit -q -am moved; BASE=$(g "$O" rev-parse HEAD)
g "$O" branch -q -D pr pushed; g "$O" config uploadpack.allowAnySHA1InWant true
P="$T/repo"; git clone -q --no-local "$O" "$P"; mkdir -p "$P/.claude/skills"
ln -s "$S" "$P/.claude/skills/review-pr"
mkdir -p "$T/bin" "$T/tmp"
# fetch.sh fetches from https://github.com/x/y: here, the origin repository. Set in the
# clone's own config, not the environment: has_commit fetches through git_pinned, which
# drops every inherited GIT_* variable.
g "$P" config "url.$O.insteadOf" "https://github.com/x/y"

# gh: the PR's metadata, an empty page of reviews and of inline comments, the base
# branch's tip, eight CI runs (11 failed, its log; 12 failed, its log not served; 13
# green; 14 timed out, its log; 15 failed, its log expired, gh 2.87's text for GitHub's
# 410; 16 cancelled; 17 awaiting approval; 18 failed to start), the linked issue (none
# unless ISSUE=1), the reviewer's login (`api user`), and the commits API. Any other
# call -- a diff, a second run list among them -- is refused and recorded.
cat > "$T/bin/gh" <<GH
#!/usr/bin/env bash
case "\$1 \$2" in
  "pr view")
    # STATE: a PR merged or closed (open by default).
    case "\$*" in
      *mergeCommit*|*mergedAt*) echo "\$*" >> "$T/refused"; exit 1 ;;
      *) python3 -c 'import json, os
print(json.dumps({"title": "big", "body": "", "number": 1, "labels": [], "files": [],
  "author": {"login": "someone"}, "reviews": [], "comments": [], "baseRefName": "main",
  "baseRefOid": "$BASE", "headRefOid": os.environ.get("HEADOID", "$HEAD"),
  "state": os.environ.get("STATE", "OPEN")}),
  end="")' ;;
    esac ;;
  "api graphql")
    # CUT: GitHub refuses the reviews, cutting a fetch short after it marked its run.
    [ -z "\${CUT:-}" ] || exit 1
    case "\$3 \$*" in
      # ODDREVIEW: one review, posted on a commit the clone does not have.
      --paginate*) nodes=""
        [ -z "\${ODDREVIEW:-}" ] || nodes='{"id":"R1","author":{"login":"other"},"commit":{"oid":"'"$(printf 'e%.0s' {1..40})"'"},"submittedAt":"2026-01-01T00:00:00Z","state":"COMMENTED","body":"looks fine","lastEditedAt":null,"editor":null}'
        echo '[{"data":{"repository":{"pullRequest":{"reviews":{"pageInfo":{"hasNextPage":false,"endCursor":null},"nodes":['"\$nodes"']}}}}}]' ;;
      # The linked issue: none (jq prints nothing); NOISSUE, GitHub cannot be asked.
      # ISSUE: the PR links one (printed as the jq filter leaves it).
      *closingIssuesReferences*) [ -z "\${NOISSUE:-}" ] || { echo "HTTP 502" >&2; exit 1; }
        [ -z "\${ISSUE:-}" ] || echo '{"number":5,"title":"crash","body":"steps"}' ;;
      *) echo "\$*" >> "$T/refused"; exit 1 ;;
    esac ;;
  "api --paginate")
    case "\$3 \$4" in
      */comments*) : ;;
      # Every job at the head, in one call: a gpu job skipped (its workflow concluded
      # success) and a unit job that failed.
      "--slurp repos/x/y/commits/$HEAD/check-runs?per_page=100")
        # NOJOBS: GitHub refuses the head's jobs.
        [ -z "\${NOJOBS:-}" ] || exit 1
        echo '[{"total_count":4,"check_runs":[{"id":21,"name":"gpu tests","head_sha":"$HEAD","status":"completed","conclusion":"skipped"},{"id":22,"name":"unit tests","head_sha":"$HEAD","status":"completed","conclusion":"failure","output":{"annotations_count":1}},{"id":23,"name":"shard 3","head_sha":"$HEAD","status":"completed","conclusion":"cancelled","output":{"annotations_count":1}},{"id":24,"name":"lint","head_sha":"$HEAD","status":"completed","conclusion":"success","output":{"annotations_count":2}}]}]' ;;
      *) echo "\$*" >> "$T/refused"; exit 1 ;;
    esac ;;
  "run list")
    case "\$*" in
      *--status*|*--jq*) echo "\$*" >> "$T/refused"; exit 1 ;;
      # NORUNS: GitHub refuses the head's runs.
      *) [ -z "\${NORUNS:-}" ] || exit 1
         echo '[{"databaseId":11,"conclusion":"failure"},{"databaseId":12,"conclusion":"failure"},{"databaseId":13,"conclusion":"success"},{"databaseId":14,"conclusion":"timed_out"},{"databaseId":15,"conclusion":"failure"},{"databaseId":16,"conclusion":"cancelled"},{"databaseId":17,"conclusion":"action_required"},{"databaseId":18,"conclusion":"startup_failure"}]' ;;
    esac ;;
  "run view")
    case "\$3" in
      11) echo "build  step  boom" ;;
      12) echo "HTTP 502: Bad Gateway" >&2; exit 1 ;;
      14) echo "test  step  timed out" ;;
      15) echo "failed to get run log: HTTP 410: Server Error (https://api.github.com/repos/x/y/actions/runs/15/logs)" >&2; exit 1 ;;
      *) echo "\$*" >> "$T/refused"; exit 1 ;;
    esac ;;
  # A failed or cancelled job's annotations: 22's are served, 23's refused; a green
  # job's (24) are never asked for.
  "api repos/x/y/check-runs/22/annotations?per_page=100")
    echo '[{"annotation_level":"failure","message":"The self-hosted runner lost communication with the server."}]' ;;
  "api repos/x/y/check-runs/23/annotations?per_page=100") echo "HTTP 502" >&2; exit 1 ;;
  # The reviewer's login, asked only when the PR has reviews (ODDREVIEW).
  "api user") echo me ;;
  # The base branch's tip; NOBRANCH: GitHub cannot be asked.
  "api repos/x/y/branches/main")
    [ -z "\${NOBRANCH:-}" ] || { echo "HTTP 502" >&2; exit 1; }
    # NULLBRANCH: an answer that is no commit (jq's null where the sha is absent).
    [ -z "\${NULLBRANCH:-}" ] || { echo null; exit 0; }; echo "$BASE" ;;
  # A commit git could not fetch: GitHub has none (gh 2.87's text for its 422), or with
  # HELD, GitHub has it; with DOWN, GitHub cannot be asked.
  "api repos/x/y/commits/"*)
    [ -z "\${DOWN:-}" ] || { echo "HTTP 502: Bad Gateway" >&2; exit 1; }
    [ -z "\${HELD:-}" ] || { echo "\${2#repos/x/y/commits/}"; exit 0; }
    echo "gh: No commit found for SHA: x (HTTP 422)" >&2; exit 1 ;;
  *) echo "\$*" >> "$T/refused"; echo "gh stub: \$*" >&2; exit 1 ;;
esac
GH
chmod +x "$T/bin/gh"

fails=0
check() {  # <name> <got> <want>
  if [ "$2" != "$3" ]; then echo "  ❌ $1: got '$2', want '$3'"; fails=1; else echo "  ✅ $1"; fi
}

# Run from a subdirectory of the repository, the scratch dir named relative to it:
# fetch.sh moves to the top level itself.
W="$T/work"; mkdir -p "$W" "$P/sub"
rc=0; (cd "$P/sub" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK=../../work bash "$S/fetch.sh" 'x/y#1') \
  > "$T/out" 2>&1 || rc=$?
check "a PR over GitHub's 20000-line diff cap is fetched, and the fetch goes on" "$rc" "0"
[ "$rc" -eq 0 ] || sed 's/^/    /' "$T/out"
check "its pr.diff is git's, every line of it" "$(grep -c '^+[0-9]' "$W/pr.diff" 2>/dev/null)" "$LINES"
check "the same bytes as git's diff from the merge base to the head" \
  "$(cmp -s "$W/pr.diff" <(git -C "$P" diff --no-ext-diff --no-textconv --diff-algorithm=myers -M --binary "$FORK" "$HEAD") && echo same || echo differs)" "same"
check "gh was asked for no diff, nor anything else it does not answer" \
  "$(cat "$T/refused" 2>/dev/null)" ""
check "the run's facts were recorded from it" "$([ -s "$W/scope.json" ] && echo yes || echo no)" "yes"
check "a failed run's failed-step log is fetched" "$(cat "$W/ci/failed-11.log" 2>/dev/null)" "build  step  boom"
check "a log gh could not fetch holds gh's error, not nothing" \
  "$(cat "$W/ci/failed-12.log" 2>/dev/null)" "HTTP 502: Bad Gateway"
check "a green run has no log" "$([ -e "$W/ci/failed-13.log" ] && echo yes || echo no)" "no"
check "every job at the head is fetched in one call: a skipped one reads as skipped" \
  "$(grep -c '"conclusion":"skipped"' "$W/ci/check_runs.json" 2>/dev/null)" "1"
check "the jobs are facts a seat copies" "$(grep -c ' ci/check_runs.json' "$W/artifacts.txt")" "1"
check "a timed-out run's failed-step log is fetched" "$(cat "$W/ci/failed-14.log" 2>/dev/null)" "test  step  timed out"
check "an expired log holds gh's 410 error" "$(cat "$W/ci/failed-15.log" 2>/dev/null)" \
  "failed to get run log: HTTP 410: Server Error (https://api.github.com/repos/x/y/actions/runs/15/logs)"
check "a failed job's annotations are fetched" \
  "$(grep -c 'lost communication' "$W/ci/annotations-22.json" 2>/dev/null)" "1"
check "a job whose annotations GitHub refuses leaves no file" \
  "$(ls "$W/ci/" | grep -c '^annotations-23')" "0"
check "a green job's annotations are not asked for" \
  "$([ -e "$W/ci/annotations-24.json" ] && echo yes || echo no)" "no"
check "a cancelled run has no log" "$([ -e "$W/ci/failed-16.log" ] && echo yes || echo no)" "no"
check "a run awaiting approval has no log" "$([ -e "$W/ci/failed-17.log" ] && echo yes || echo no)" "no"
check "a run that failed to start has no log" "$([ -e "$W/ci/failed-18.log" ] && echo yes || echo no)" "no"
check "run from a subdirectory, the merge target is in the scratch dir" \
  "$([ -f "$W/merge-target/a.txt" ] && echo yes || echo no)" "yes"
check "the merge target is a worktree locked as review-pr's, which is how a later fetch finds it" \
  "$(git -C "$P" worktree list --porcelain | grep -c '^locked review-pr$')" "1"
# A second fetch into a run already fetched (a second finder re-running Step 0) is refused
# before it writes anything: every finder's steps.json and the merge target are as they were.
echo filled > "$W/finder-a/steps.json"
rc=0; (cd "$P" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK="$W" bash "$S/fetch.sh" 'x/y#1') \
  > "$T/out2" 2>&1 || rc=$?
check "a second fetch into a fetched run is refused" "$rc" "1"
check "and leaves a finder's steps.json as it was" "$(cat "$W/finder-a/steps.json")" "filled"
# A day-old review's merge target is a run someone may still read (another session's, in
# a shared repository): the next fetch leaves it.
touch -d '2 days ago' "$W/merge-target"
# Its REVIEW_WORK is a bare relative name, and CDPATH names a directory holding one alike:
# the run is the caller's directory, never the one CDPATH would find.
# A review's merge target whose directory is already gone: the next fetch unlocks its
# record (git's own prune then expires it) instead of leaving it locked for ever.
g "$P" worktree add -q --lock --reason review-pr --detach "$T/gone" "$FORK"
rm -rf "$T/gone"
W2="$P/w2rel"; mkdir -p "$W2" "$T/decoy/w2rel"
rc=0; (cd "$P" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" CDPATH="$T/decoy" REVIEW_WORK=w2rel \
  bash "$S/fetch.sh" 'x/y#1') > "$T/out3" 2>&1 || rc=$?
check "a later fetch runs" "$rc" "0"
check "into the caller's relative REVIEW_WORK, with CDPATH set" \
  "$([ -s "$W2/pr.diff" ] && [ -z "$(ls -A "$T/decoy/w2rel")" ] && echo yes || echo no)" "yes"
check "and leaves the day-old review's merge target, still locked" \
  "$([ -e "$W/merge-target/a.txt" ] && echo kept || echo removed)" "kept"
check "beside its own" "$(git -C "$P" worktree list --porcelain | grep -c '^locked review-pr$')" "2"
check "and unlocks the one whose directory is gone" \
  "$(git -C "$P" worktree list --porcelain | grep -A3 "^worktree $T/gone\$" | grep -c '^locked')" "0"
check "the run is marked as fetch.sh's" "$([ -f "$W2/review-pr.run" ] && echo yes || echo no)" "yes"
check "and its fetch finished: artifacts.txt is there, no finder's file on it" \
  "$([ -f "$W2/artifacts.txt" ] && ! grep -q steps.json "$W2/artifacts.txt" && echo yes || echo no)" "yes"
check "every file the fetch wrote is listed, the GraphQL pages of the reviews among them" \
  "$(grep -c ' reviews_graphql.json' "$W2/artifacts.txt")" "1"
check "and both finders' directories hold the skeleton" \
  "$([ -s "$W2/finder-a/steps.json" ] && [ -s "$W2/finder-b/steps.json" ] && echo yes || echo no)" "yes"
# _panel.FETCHED, what artifacts requires, is what fetch.sh writes into every run.
missing=$(python3 -c '
import pathlib, sys
sys.path.insert(0, sys.argv[1])
import _panel
print(" ".join(n for n in _panel.FETCHED if not (pathlib.Path(sys.argv[2]) / n).is_file()))' "$S" "$W2")
check "every fact the panel requires of a fetch is one fetch.sh wrote" "$missing" ""
# A fetch whose head's jobs GitHub refuses has not finished: no run a finder could cite.
W4="$T/nojobs"; mkdir -p "$W4"
rc=0; (cd "$P" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK="$W4" NOJOBS=1 \
  bash "$S/fetch.sh" 'x/y#1') > "$T/out8" 2>&1 || rc=$?
check "a fetch whose CI jobs could not be listed fails, and is not marked finished" \
  "$([ "$rc" -ne 0 ] && [ ! -e "$W4/artifacts.txt" ] && grep -q 'jobs could not be listed' "$T/out8" && echo yes || echo no)" "yes"
git -C "$P" worktree remove --force --force "$W4/merge-target" > /dev/null 2>&1
# And one whose head's runs GitHub refuses: no run a finder could cite either.
W5="$T/noruns"; mkdir -p "$W5"
rc=0; (cd "$P" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK="$W5" NORUNS=1 \
  bash "$S/fetch.sh" 'x/y#1') > "$T/out9" 2>&1 || rc=$?
check "a fetch whose CI runs could not be listed fails, and is not marked finished" \
  "$([ "$rc" -ne 0 ] && [ ! -e "$W5/artifacts.txt" ] && grep -q 'CI runs could not be listed' "$T/out9" && echo yes || echo no)" "yes"
git -C "$P" worktree remove --force --force "$W5/merge-target" > /dev/null 2>&1
# A fetch cut short (here: GitHub refuses the reviews, after the run was marked and its
# metadata written) leaves a run no later step takes, and fetch.sh says so on a retry.
W3="$T/cut"; mkdir -p "$W3"
rc=0; (cd "$P" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK="$W3" CUT=1 \
  bash "$S/fetch.sh" 'x/y#1') > "$T/out4" 2>&1 || rc=$?
check "a fetch cut short fails" "$([ "$rc" -ne 0 ] && echo yes || echo no)" "yes"
check "and leaves a marked run with no artifacts.txt" \
  "$([ -f "$W3/review-pr.run" ] && [ -s "$W3/pr_meta.json" ] && [ ! -e "$W3/artifacts.txt" ] && echo yes || echo no)" "yes"
mkdir -p "$W3/finder-a"; echo '{}' > "$W3/finder-a/steps.json"
rc=0; python3 "$S/_panel.py" check "$W3" finder-a > "$T/out5" 2>&1 || rc=$?
check "which check refuses as a fetch that did not finish" \
  "$rc $(grep -c 'fetch did not finish' "$T/out5")" "1 1"
rc=0; bash "$S/render.sh" finder "$W3" finder-a > "$T/out6" 2>&1 || rc=$?
check "and render.sh too, printing no prompt" \
  "$([ "$rc" -ne 0 ] && grep -q 'fetch did not finish' "$T/out6" && ! grep -q 'You are finder' "$T/out6" && echo yes || echo no)" "yes"
rc=0; (cd "$P" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK="$W3" \
  bash "$S/fetch.sh" 'x/y#1') > "$T/out7" 2>&1 || rc=$?
check "a retry into it is refused, naming the fetch that did not finish" \
  "$rc $(grep -c 'a fetch that did not finish' "$T/out7")" "1 1"
# A merged or closed PR is refused before anything of it is read past its metadata.
for state in MERGED CLOSED; do
  Ws="$T/$state"; mkdir -p "$Ws"
  rc=0; (cd "$P" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK="$Ws" STATE=$state \
    bash "$S/fetch.sh" 'x/y#1') > "$T/out-$state" 2>&1 || rc=$?
  check "a $state PR is refused, as one review-pr does not review" \
    "$rc $(grep -c "is $state: review-pr reviews an open PR" "$T/out-$state")" "1 1"
  check "and nothing past its metadata is read" \
    "$([ -e "$Ws/reviews.jsonl" ] || [ -e "$Ws/base_head.txt" ] && echo read || echo none)" "none"
done
# A GitHub that cannot be asked is no answer: a base tip or a linked issue it could not
# give stops the fetch, never read as "no tip" or "no linked issue".
for down in NOBRANCH NOISSUE; do
  Wd="$T/$down"; mkdir -p "$Wd"
  rc=0; (cd "$P" && env PATH="$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK="$Wd" "$down=1" \
    bash "$S/fetch.sh" 'x/y#1') > "$T/out-$down" 2>&1 || rc=$?
  check "$down: the fetch stops, saying what it could not read" \
    "$rc $(grep -cE "could not be read" "$T/out-$down")" "1 1"
  check "and is not marked finished" "$([ -e "$Wd/artifacts.txt" ] && echo yes || echo no)" "no"
done
# A commit git does not have: 0 fetched, 1 GitHub has none, 2 GitHub has it or cannot be
# asked -- the only "no" is GitHub's.
has() {  # <sha> [env...]
  local rc=0
  env PATH="$T/bin:$PATH" PROJECT_ROOT="$P" REPO_URL=https://github.com/x/y REPO=x/y \
    SKILLS_ROOT="$(dirname "$S")" "${@:2}" \
    bash -c 'source "$1/_fetch_lib.sh"; has_commit "$2"' _ "$S" "$1" 2>/dev/null || rc=$?
  echo "$rc"
}
check "a commit of the repository is fetched" "$(has "$HEAD")" "0"
check "one GitHub has none of is gone" "$(has "$(printf 'e%.0s' {1..40})")" "1"
check "one GitHub has that git did not fetch is no answer" \
  "$(has "$(printf 'e%.0s' {1..40})" HELD=1)" "2"
check "one GitHub cannot be asked about is no answer" \
  "$(has "$(printf 'e%.0s' {1..40})" DOWN=1)" "2"
check "a name that is no full sha is no answer, never resolved" "$(has "${HEAD:0:12}")" "2"
# Held is the clone's answer as every later step asks it: a commit seen only through
# the caller's GIT_* environment, or one whose object git cannot read, is not held.
A="$T/alt"; git init -q "$A"
ALT=$(g "$A" commit-tree -m alt "$(g "$A" mktree < /dev/null)")
check "one only the caller's environment holds, GitHub has: no answer" \
  "$(has "$ALT" HELD=1 GIT_ALTERNATE_OBJECT_DIRECTORIES="$A/.git/objects")" "2"
# An inherited GIT_DIR naming another repository (git sets one in hooks) changes neither
# where has_commit fetches nor where fetch.sh adds its merge target: both are the clone's.
GD=$(g "$O" commit-tree -p "$FORK" -m gitdir "$(g "$O" rev-parse "$FORK^{tree}")")
check "with another repository's GIT_DIR, a commit is still fetched" \
  "$(has "$GD" GIT_DIR="$A/.git")" "0"
check "into the clone, not into GIT_DIR's repository" \
  "$(g "$P" cat-file -t "$GD" 2>/dev/null):$(g "$A" cat-file -t "$GD" 2>/dev/null || echo none)" "commit:none"
WG="$T/work-gitdir"; mkdir -p "$WG"
rc=0; (cd "$P" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK="$WG" GIT_DIR="$A/.git" \
  bash "$S/fetch.sh" 'x/y#1') > "$T/out-gitdir" 2>&1 || rc=$?
check "with another repository's GIT_DIR, the fetch finishes" "$rc" "0"
check "its merge target is the clone's, at the base branch's tip" \
  "$(git -C "$WG/merge-target" rev-parse HEAD 2>/dev/null):$(git -C "$P" worktree list --porcelain | grep -c "^worktree $WG/merge-target\$")" "$BASE:1"
check "and none is recorded in GIT_DIR's repository" \
  "$(git -C "$A" worktree list --porcelain | grep -c '^locked review-pr$')" "0"
git -C "$P" worktree remove --force --force "$WG/merge-target" > /dev/null 2>&1
EMPTY=$(g "$P" commit-tree -m empty "$(g "$P" mktree < /dev/null)")
chmod u+w "$P/.git/objects/${EMPTY:0:2}/${EMPTY:2}"
: > "$P/.git/objects/${EMPTY:0:2}/${EMPTY:2}"
check "one whose object git cannot read, GitHub has: no answer" \
  "$(has "$EMPTY" HELD=1)" "2"
# A review's commit the clone could not fetch while GitHub holds it stops the fetch: read
# as gone, it would widen the round and drop the open findings.
WH="$T/work-held"; mkdir -p "$WH"
rc=0; (cd "$P" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK="$WH" ODDREVIEW=1 HELD=1 \
  bash "$S/fetch.sh" 'x/y#1') > "$T/out-held" 2>&1 || rc=$?
check "a review's commit GitHub holds but git could not fetch stops the fetch" \
  "$rc:$(grep -c 'could not be fetched, and GitHub may hold it' "$T/out-held")" "1:1"
check "and the run is not marked finished" "$([ -e "$WH/artifacts.txt" ] && echo yes || echo no)" "no"
# A head with no change since the merge base has no diff to review: the fetch stops.
EMPTYH=$(g "$O" commit-tree -p "$FORK" -m empty "$(g "$O" rev-parse "$FORK^{tree}")")
WE="$T/work-empty"; mkdir -p "$WE"
rc=0; (cd "$P" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK="$WE" HEADOID="$EMPTYH" \
  bash "$S/fetch.sh" 'x/y#1') > "$T/out-empty" 2>&1 || rc=$?
check "a head with no diff from the merge base stops the fetch" \
  "$rc:$(grep -c 'no diff between the merge base and the head' "$T/out-empty")" "1:1"
check "and that run is not marked finished" "$([ -e "$WE/artifacts.txt" ] && echo yes || echo no)" "no"
# A linked issue is a fact the run keeps; the first fetch above linked none and kept none.
WI="$T/work-issue"; mkdir -p "$WI"
rc=0; (cd "$P" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK="$WI" ISSUE=1 \
  bash "$S/fetch.sh" 'x/y#1') > "$T/out-issue" 2>&1 || rc=$?
check "a linked issue is fetched into pr_issue.json" \
  "$rc:$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["number"])' "$WI/pr_issue.json" 2>&1)" "0:5"
check "and listed as a fact" "$(grep -c ' pr_issue.json' "$WI/artifacts.txt")" "1"
check "no linked issue, no pr_issue.json" "$([ -e "$W/pr_issue.json" ] && echo yes || echo no)" "no"
git -C "$P" worktree remove --force --force "$WI/merge-target" > /dev/null 2>&1
# A merge target git cannot check out (here a git whose `worktree add` fails) is said so,
# and the fetch still finishes: base files are read with git show.
mkdir -p "$T/nowt"
printf '#!/usr/bin/env bash\nfor a in "$@"; do [ "$a" = worktree ] && exit 1; done\nexec %s "$@"\n' \
  "$(command -v git)" > "$T/nowt/git"
chmod +x "$T/nowt/git"
WT="$T/work-nowt"; mkdir -p "$WT"
rc=0; (cd "$P" && PATH="$T/nowt:$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK="$WT" \
  bash "$S/fetch.sh" 'x/y#1') > "$T/out-nowt" 2>&1 || rc=$?
check "a merge target git cannot check out is said unavailable, and the fetch finishes" \
  "$rc:$(grep -c '^MERGE TARGET: unavailable' "$WT/merge_target.txt"):$([ -f "$WT/artifacts.txt" ] && echo done)" "0:1:done"
# A base tip GitHub answers with no commit id stops the fetch before it is recorded.
WN="$T/work-null"; mkdir -p "$WN"
rc=0; (cd "$P" && PATH="$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK="$WN" NULLBRANCH=1 \
  bash "$S/fetch.sh" 'x/y#1') > "$T/out-null" 2>&1 || rc=$?
check "a base tip that is no commit id stops the fetch" \
  "$rc:$(grep -c "base branch's tip of PR #1 could not be read" "$T/out-null")" "1:1"
check "and nothing records it" \
  "$(ls "$WN" | grep -cE '^(base_head.txt|artifacts.txt)$')" "0"
# A REVIEW_WORK that is a file, and a fetch outside any repository, are refused.
: > "$T/afile"
rc=0; (cd "$P" && PATH="$T/bin:$PATH" REVIEW_WORK="$T/afile" bash "$S/fetch.sh" 'x/y#1') \
  > "$T/out-file" 2>&1 || rc=$?
check "a REVIEW_WORK that is no directory is refused" \
  "$rc:$(grep -c 'is not a directory' "$T/out-file")" "1:1"
mkdir -p "$T/norepo" "$T/work-norepo"
rc=0; (cd "$T/norepo" && PATH="$T/bin:$PATH" GIT_CEILING_DIRECTORIES="$T" REVIEW_WORK="$T/work-norepo" \
  bash "$S/fetch.sh" 'x/y#1') > "$T/out-norepo" 2>&1 || rc=$?
check "a fetch outside any repository is refused" \
  "$rc:$(grep -c 'must run inside the repository it reviews' "$T/out-norepo")" "1:1"
# Too old a git or Python is refused before anything is written: a git that names
# itself 2.42 (every other call goes to the real one), a python3 whose version probe
# fails; and render.sh refuses that python3 too.
mkdir -p "$T/oldgit" "$T/oldpy"
printf '#!/usr/bin/env bash\n[ "$1" = --version ] && { echo "git version 2.42.0"; exit 0; }\nexec %s "$@"\n' \
  "$(command -v git)" > "$T/oldgit/git"
printf '#!/usr/bin/env bash\n[ "$1" = -c ] && exit 1\nexec %s "$@"\n' "$(command -v python3)" > "$T/oldpy/python3"
chmod +x "$T/oldgit/git" "$T/oldpy/python3"
for old in git:oldgit:"git 2.43" python:oldpy:"Python 3.10"; do
  IFS=: read -r what dir want <<<"$old"
  WV="$T/work-$dir"; mkdir -p "$WV"
  rc=0; (cd "$P" && PATH="$T/$dir:$T/bin:$PATH" TMPDIR="$T/tmp" REVIEW_WORK="$WV" \
    bash "$S/fetch.sh" 'x/y#1') > "$T/out-$dir" 2>&1 || rc=$?
  check "too old a $what is refused" "$rc:$(grep -c "needs $want or later" "$T/out-$dir")" "1:1"
  check "and nothing is written for it" "$(ls -A "$WV")" ""
done
rc=0; PATH="$T/oldpy:$PATH" bash "$S/render.sh" finder "$W" finder-a > "$T/out-render" 2>&1 || rc=$?
check "render.sh refuses too old a Python" \
  "$rc:$(grep -c 'needs Python 3.10 or later' "$T/out-render")" "1:1"
git -C "$P" worktree remove --force --force "$W/merge-target" > /dev/null 2>&1
git -C "$P" worktree remove --force --force "$W2/merge-target" > /dev/null 2>&1

rm -rf "$T"
[ "$fails" -eq 0 ] && echo "ok" || { echo "FAILED"; exit 1; }
