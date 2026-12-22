# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
#
# fetch.sh's parts, as functions: fetch.sh sources this file and calls them. Each reads
# and sets fetch.sh's globals (WORK, PROJECT_ROOT, SKILLS_ROOT, ...).

# The value at <key>... in the JSON file <file>, "" when it is null or absent.
json_at() {  # <file> <key>...
  python3 -c '
import json, sys
v = json.load(open(sys.argv[1]))
for k in sys.argv[2:]:
    v = (v or {}).get(k)
print(v or "")' "$@"
}

# The issue GitHub links as closed by the PR (closingIssuesReferences): number, title,
# body; nothing when it links none. Fails when GitHub cannot be asked: no answer is never
# "no linked issue".
linked_issue() {  # reads REPO PR
  gh api graphql -F owner="${REPO%/*}" -F name="${REPO#*/}" -F number="$PR" -f query='
    query($owner: String!, $name: String!, $number: Int!) {
      repository(owner: $owner, name: $name) { pullRequest(number: $number) {
        closingIssuesReferences(first: 1) { nodes { number title body } } } } }' \
    --jq '.data.repository.pullRequest.closingIssuesReferences.nodes[0] | select(.) | {number, title, body}'
}

# The run's attribute source into ATTR_SOURCE, as _scope.py decides it for every git call
# whose answer .gitattributes can change (_scope.attr_source: the merge base of
# pr_meta.json's base and head); empty when git cannot name it or the clone's own state
# would change the answers (_scope.clone_refusal).
attr_source() {  # reads WORK PROJECT_ROOT SKILLS_ROOT; sets ATTR_SOURCE
  ATTR_SOURCE=$(python3 "$SKILLS_ROOT/review-pr/_scope.py" attr-source "$WORK" "$PROJECT_ROOT") \
    || ATTR_SOURCE=""
}

# git in the project with the attributes of ATTR_SOURCE, never the checkout's: every
# attribute-sensitive git call here goes through it, as _scope.git_at runs git: no
# inherited GIT_* variable (a GIT_DIR would point it at another repository), no system
# or global config, and the clone's config pinned as _scope.PINNED_CONFIG pins it
# (_applies_test.py holds the two lists equal). core.attributesFile among them: an
# attributes file of the clone's or the user's, which --attr-source alone still reads,
# would set a `merge=union` that merges a conflicting PR. ATTR_SOURCE is empty where
# _scope.clone_refusal refuses the clone (attr_source), and git_attr then stops.
GIT_ATTR_PINNED=(
  -c core.quotePath=true -c core.abbrev=auto -c diff.suppressBlankEmpty=false
  -c diff.renameLimit=1000 -c core.bigFileThreshold=512m -c core.attributesFile=/dev/null
  -c diff.indentHeuristic=true
)
git_pinned() {  # reads PROJECT_ROOT; git in the project as git_attr runs it, no attr-source
  (
    for v in $(compgen -e); do [[ $v == GIT_* ]] && unset "$v"; done
    GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null LC_ALL=C exec git -C "$PROJECT_ROOT" \
      "${GIT_ATTR_PINNED[@]}" "$@"
  )
}
git_attr() {  # reads PROJECT_ROOT ATTR_SOURCE
  : "${ATTR_SOURCE:?no attribute source: run attr_source}"
  git_pinned --attr-source="$ATTR_SOURCE" "$@"
}

# pr.diff: git's diff from the merge base of
# pr_meta.json's base and head to that head, every binary change in it, at the merge
# base's attributes (_scope.pr_diff). git has no line cap; an empty diff fails, and so
# does one git cannot make, with git's reason.
merge_base_diff() {  # reads WORK PROJECT_ROOT SKILLS_ROOT; writes $WORK/pr.diff
  python3 "$SKILLS_ROOT/review-pr/_scope.py" pr-diff "$WORK" "$PROJECT_ROOT" > "$WORK/pr.diff" \
    || { echo "git could not make the PR's diff (the line above says why)" >&2; return 1; }
  [ -s "$WORK/pr.diff" ] || { echo "no diff between the merge base and the head" >&2; return 1; }
}

# Whether <sha> is a commit here, as _scope.py asks it of the clone for every later step
# (`held`): 0 it is, fetched by its sha from the PR's repository if it was not; 1 GitHub
# has no such commit (its commits API answers 404 or 422); 2 GitHub has it, or could not
# be asked, and the clone still does not hold it. Only 1 is "no".
has_commit() {  # reads PROJECT_ROOT REPO_URL REPO SKILLS_ROOT; <sha>
  local said rc=0
  grep -qE '^[0-9a-f]{40}$' <<<"$1" || return 2
  held "$1" || rc=$?
  [ "$rc" = 0 ] && return 0
  [ "$rc" = 1 ] || return 2
  git -C "$PROJECT_ROOT" fetch -q --no-write-fetch-head "$REPO_URL" "$1" 2>/dev/null \
    && held "$1" && return 0
  said=$(gh api "repos/$REPO/commits/$1" --jq .sha 2>&1) && return 2
  grep -qE 'HTTP (404|422)' <<<"$said" && return 1
  return 2
}

# Whether the clone holds commit <sha>: 0 yes, 1 git has none it can read, 3 git could
# not answer (_scope.py is_commit, the one reader of it).
held() {  # reads PROJECT_ROOT SKILLS_ROOT; <sha>
  python3 "$SKILLS_ROOT/review-pr/_scope.py" held "$PROJECT_ROOT" "$1"
}

# The base branch's tip: what an open PR's head merges into now (the metadata's
# baseRefOid can remain the merge base after the branch moves on). GitHub closes a PR
# whose base branch is deleted and retargets one whose base branch is renamed, so an
# open PR's base branch has a tip: a lookup that gives none fails.
base_tip() {  # reads WORK REPO
  local ref path
  ref=$(json_at "$WORK/pr_meta.json" baseRefName)
  path=$(python3 -c \
    'import sys,urllib.parse; print(urllib.parse.quote(sys.argv[1], safe=""))' "$ref")
  gh api "repos/$REPO/branches/$path" --jq .commit.sha
}

# Whether the PR's head still merges into the merge target: git's own three-way merge of
# the two commits (`merge-tree --write-tree`), whose exit code is the answer -- 0 clean,
# 1 conflicted, anything else no answer. No working tree is read and no diff is applied,
# and the merge drivers come from the merge base's .gitattributes (git_attr), never the
# checkout's (a PR's own `merge=union` there would make a conflicting head merge cleanly):
# a binary file, a rename or the checkout this runs in cannot change it. No attribute source is no answer. The fact goes to
# applies.json (the reviewer reads it there), with the merged tree git wrote
# when the merge is
# clean (`merged_tree`, the first field of its -z output: triage.py symbols resolves
# the PR's imports in it); its words, printed, are applies.txt.
applies_check() {  # reads WORK PROJECT_ROOT BASE_SHA HEAD_SHA ATTR_SOURCE
  local rc=0
  # git also exits 1 when it cannot read a commit, so both are shown to be commits first;
  # one that is not is no answer (2).
  : > "$WORK/merge_tree.out"
  if [ -z "${ATTR_SOURCE:-}" ]; then
    echo "no attribute source (the PR's merge base) is known" > "$WORK/merge_tree.err"; rc=2
  elif git_pinned cat-file -e "${BASE_SHA}^{commit}" 2>"$WORK/merge_tree.err" \
     && git_pinned cat-file -e "${HEAD_SHA}^{commit}" 2>"$WORK/merge_tree.err"; then
    git_attr merge-tree --write-tree --name-only --no-messages -z \
      "$BASE_SHA" "$HEAD_SHA" > "$WORK/merge_tree.out" 2>"$WORK/merge_tree.err" || rc=$?
  else
    rc=2
  fi
  python3 -c '
import json, os, subprocess, sys
base, head, rc, out, root = sys.argv[1:6]
tree = None
if rc == "0":
    first = open(out, "rb").read().split(b"\0")[0].decode()
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    kind = subprocess.run(["git", "-C", root, "cat-file", "-t", "--end-of-options", first],
                          capture_output=True, text=True, check=False, env=env).stdout.strip()
    tree = first if kind == "tree" else None
facts = {"base": base, "head": head, "applies": {"0": True, "1": False}.get(rc),
         "git_rc": int(rc), "merged_tree": tree}
print(json.dumps(facts))' "$BASE_SHA" "$HEAD_SHA" "$rc" \
    "$WORK/merge_tree.out" "$PROJECT_ROOT" > "$WORK/applies.json"
  case "$rc" in
    0) echo "APPLIES: the PR's head $HEAD_SHA merges cleanly into merge target $BASE_SHA (git merge-tree)" ;;
    1) echo "STALE: the PR's head $HEAD_SHA conflicts with merge target $BASE_SHA (git merge-tree) -- the PR needs a rebase,"
       echo "  and any CI result on it describes a tree that has moved. git merge-tree --name-only (the merged tree, then each conflicted path):"
       tr '\0' '\n' < "$WORK/merge_tree.out"; cat "$WORK/merge_tree.err" ;;
    *) echo "UNKNOWN: git could not merge $HEAD_SHA into $BASE_SHA (exit $rc); whether the PR needs a rebase is not known:"
       tr '\0' '\n' < "$WORK/merge_tree.out"; cat "$WORK/merge_tree.err" ;;
  esac
  rm -f "$WORK/merge_tree.out" "$WORK/merge_tree.err"
}

# The PR's files as they are at its head, under $WORK/head, for the agents to read: each
# the blob git holds (_scope.py head-images), written whole, so a tree is never rebuilt
# path by path from a list that also holds what the head deleted, nothing the PR's
# .gitattributes or the checkout's config says converts it, and a symbolic link is a file
# holding its target. A path with no blob at head fails the fetch; no list from git
# leaves $WORK/head empty, and says so.
head_images() {  # reads WORK SKILLS_ROOT
  mkdir -p "$WORK/head"
  local rc=0
  python3 "$SKILLS_ROOT/review-pr/_scope.py" head-images "$WORK" "$WORK/head" || rc=$?
  case "$rc" in
    0) ;;
    4) echo "note: git could not name the PR's files; no head images for the agents" >&2 ;;
    *) echo "head images could not be written (exit $rc)" >&2; return 1 ;;
  esac
}

# triage.py's artifacts, from git's facts alone -- scope.json, applies.json and the blobs
# of the PR's commits: rules.txt and rules.json (the families and rules derived for the
# PR's files), rules_expanded.txt (those rules' bodies from _rules_data.py) and symbols.txt
# (the PR's new imports, resolved in the merged tree). pr.diff is no input of any of
# them (triage_test.py: unreadable, or garbage, every artifact is the same).
triage_artifacts() {  # reads WORK SKILLS_ROOT; after applies_check
  local t="$SKILLS_ROOT/review-pr/triage.py"
  "$t" rules "$WORK/rules.json" "$WORK/scope.json" | tee "$WORK/rules.txt"
  if ! "$t" expand "$WORK/rules.json" > "$WORK/rules_expanded.txt"; then
    echo "rule bodies could not be expanded; _rules_data.py has drifted from the deriver" >&2
    return 1
  fi
  "$t" symbols "$WORK/scope.json" "$WORK/applies.json" | tee "$WORK/symbols.txt"
}

# The reviews from GraphQL, which says whether a review's body was edited after it was
# submitted and by whom (lastEditedAt, editor; the REST API says neither). _scope.py
# counts the rounds from the reviewer's own reviews alone (author, commit and body); the
# newest one's block holds the open findings, and an edited body holds none. The pages are
# saved as GitHub sent them, one JSON array of pages (--slurp); _scope.py maps them to
# reviews.jsonl (rows_from_graphql), and a page that is not the reviews connection, or a
# last page with a next one, stops the run. Then the inline comments, from the REST API,
# into review_comments.json (inline_comments prints them).
pr_reviews() {  # reads WORK SKILLS_ROOT REPO PR
  gh api graphql --paginate --slurp -F owner="${REPO%/*}" -F name="${REPO#*/}" -F number="$PR" -f query='
    query($owner: String!, $name: String!, $number: Int!, $endCursor: String) {
      repository(owner: $owner, name: $name) { pullRequest(number: $number) {
        reviews(first: 100, after: $endCursor) {
          pageInfo { hasNextPage endCursor }
          nodes { id author { login } commit { oid } submittedAt state body
                  lastEditedAt editor { login } url } } } } }' \
    > "$WORK/reviews_graphql.json"
  python3 "$SKILLS_ROOT/review-pr/_scope.py" reviews "$WORK"
  gh api --paginate "repos/$REPO/pulls/$PR/comments" --jq '.[]' \
    | python3 -c 'import json,sys; print(json.dumps([json.loads(l) for l in sys.stdin if l.strip()]))' \
    > "$WORK/review_comments.json"
}

# The inline comments, appended to comments.txt, every one whole, a bot's among them,
# headed by its author's login (_scope.inline_lines).
inline_comments() {  # reads WORK SKILLS_ROOT
  python3 "$SKILLS_ROOT/review-pr/_scope.py" inline "$WORK" >> "$WORK/comments.txt"
}
