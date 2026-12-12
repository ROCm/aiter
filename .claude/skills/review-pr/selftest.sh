#!/usr/bin/env bash
# No-GPU checks for the manual PR review skill.
set -uo pipefail
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ok=0; bad=0
t() {  # <name> <got> <want>
  if [ "$2" = "$3" ]; then echo "  ✅ $1"; ok=$((ok + 1))
  else echo "  ❌ $1 — got '$2', want '$3'"; bad=$((bad + 1)); fi
}

echo "[independent refutation]"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
printf 'NONE AVAILABLE -- the refuter did not finish within 3300s on this box\n' > "$tmp/independent.txt"

# An unavailable independent refuter must be disclosed on the card.
printf 'Review (advisory): \342\232\240 NEEDS WORK\n\342\232\240 a reported finding\n' > "$tmp/card.md"
sed -i '0,/^Review (advisory):/s//Review (advisory, not independently refuted):/' "$tmp/card.md"
rc=0; python3 "$S/triage.py" independent "$tmp/independent.txt" "$tmp/card.md" >/dev/null 2>&1 || rc=$?
t "downgraded card passes the independent gate" "$rc" "0"

# And the guard still bites: an unavailable refutation the card does not admit must stay red.
printf 'Review (advisory): \342\232\240 NEEDS WORK\n\342\232\240 a reported finding\n' > "$tmp/card.md"
rc=0; python3 "$S/triage.py" independent "$tmp/independent.txt" "$tmp/card.md" >/dev/null 2>&1 || rc=$?
t "a silent downgrade is rejected" "$rc" "1"

echo "[design gate]"
# Step 7.8's gate, driven like the independent gate above. The routing is the checkable
# half -- the person is on the roster and not the author, the size is the PR's real size,
# an over-bar PR carries a split -- and a routing gate that cannot go red is a rubber stamp,
# so each rule gets its negative case here.
design_gate() {  # <design.txt> <card.md> <reviewers.txt> <pr_meta.json> -> problem kinds, or "routed"
  local d out rc; d=$(mktemp -d)
  printf '%s\n' "$1" > "$d/design.txt"
  printf '%s\n' "$2" > "$d/card.md"
  printf '%s\n' "$3" > "$d/reviewers.txt"
  printf '%s' "$4" > "$d/pr_meta.json"
  out=$(python3 "$S/triage.py" design "$d/design.txt" "$d/card.md" \
        "$d/reviewers.txt" "$d/pr_meta.json" 2>/dev/null); rc=$?
  rm -rf "$d"
  if [ "$rc" -eq 0 ]; then echo routed
  else printf '%s\n' "$out" | grep -E '^[A-Z][A-Z -]+:' | sed 's/:.*//' | paste -sd, -; fi
}
dg_roster='# roster
bob (git-log, aiter/fused_moe.py)
carol
alice'
dg_meta_small='{"title":"fix the moe gate","author":{"login":"alice"},"files":[{"path":"aiter/fused_moe.py","additions":20,"deletions":5}]}'
dg_meta_wide='{"title":"fix the moe gate","author":{"login":"alice"},"files":[{"path":"aiter/fused_moe.py","additions":20,"deletions":5},{"path":"aiter/mla.py","additions":3,"deletions":1}]}'
dg_meta_big='{"title":"fix the moe gate","author":{"login":"alice"},"files":[{"path":"aiter/fused_moe.py","additions":1200,"deletions":0}]}'
dg_design='DESIGN: route the expert through the per-expert gate rather than the shared one
HUMAN: recommend bob review whether the per-expert gate in fused_moe.py holds at TP=8'
dg_card='Review (advisory): NEEDS WORK
Size: 25 lines / 1 files
Design (advisory): route the expert through the per-expert gate rather than the shared one
Human: recommend bob review whether the per-expert gate in fused_moe.py holds at TP=8'
t "a routed design passes" "$(design_gate "$dg_design" "$dg_card" "$dg_roster" "$dg_meta_small")" "routed"
# The card's header block spells its separators with an em-dash (Validation/Perf style) while
# design.txt's house style is `--` (refutations.txt style). A worker following the card
# template to the letter wrote `NONE — <reason>` and reded DESIGN-DISAGREES on a card that
# said exactly what design.txt said -- found by dry-running the documented formats, not by
# reading the regex. Pin both spellings.
t "a NONE design written in the card's em-dash style passes" \
  "$(design_gate 'DESIGN: NONE -- a tooling-only change inside the existing skill layout
HUMAN: N/A -- no design decision to route' \
    'Review (advisory): NEEDS WORK
Size: 25 lines / 1 files
Design (advisory): NONE — a tooling-only change inside the existing skill layout
Human: N/A — no design decision to route' \
    "$dg_roster" "$dg_meta_small")" "routed"
t "a card with no Size line is rejected" \
  "$(design_gate "$dg_design" "$(printf '%s\n' "$dg_card" | grep -v '^Size:')" "$dg_roster" "$dg_meta_small")" "UNREPORTED-SIZE"
t "an empty design.txt is a skipped step" \
  "$(design_gate '' "$dg_card" "$dg_roster" "$dg_meta_small")" "DESIGN MISSING"
t "a size the PR does not have is rejected" \
  "$(design_gate "$dg_design" "$dg_card" "$dg_roster" "$dg_meta_wide")" "SIZE-MISMATCH"
t "an off-roster person is rejected" \
  "$(design_gate 'DESIGN: route the expert through the per-expert gate rather than the shared one
HUMAN: recommend dave review whether the per-expert gate in fused_moe.py holds at TP=8' \
    'Review (advisory): NEEDS WORK
Size: 25 lines / 1 files
Design (advisory): route the expert through the per-expert gate rather than the shared one
Human: recommend dave review whether the per-expert gate in fused_moe.py holds at TP=8' \
    "$dg_roster" "$dg_meta_small")" "OFF-ROSTER"
t "routing back to the PR author is rejected" \
  "$(design_gate 'DESIGN: route the expert through the per-expert gate rather than the shared one
HUMAN: recommend alice review whether the per-expert gate in fused_moe.py holds at TP=8' \
    'Review (advisory): NEEDS WORK
Size: 25 lines / 1 files
Design (advisory): route the expert through the per-expert gate rather than the shared one
Human: recommend alice review whether the per-expert gate in fused_moe.py holds at TP=8' \
    "$dg_roster" "$dg_meta_small")" "SELF-ROUTED"
dg_author_meta='{"title":"fix the moe gate","author":{"login":"alice","name":"Alice Smith"},"files":[{"path":"aiter/fused_moe.py","additions":20,"deletions":5}]}'
dg_no_reviewer='N/A -- nobody independent has worked on these paths'
t "the author by Git display name does not make a roster routable" \
  "$(design_gate "${dg_design%HUMAN:*}HUMAN: $dg_no_reviewer" \
    "${dg_card%Human:*}Human: $dg_no_reviewer" 'Alice Smith (git-log, fused_moe.py)' \
    "$dg_author_meta")" "routed"
dg_self_route='recommend ALICE SMITH review whether the per-expert gate in fused_moe.py holds at TP=8'
t "routing to the author by display name is rejected" \
  "$(design_gate "${dg_design%HUMAN:*}HUMAN: $dg_self_route" \
    "${dg_card%Human:*}Human: $dg_self_route" 'Alice Smith' "$dg_author_meta")" "SELF-ROUTED"
t "a question about nothing in the PR is rejected" \
  "$(design_gate 'DESIGN: route the expert through the per-expert gate rather than the shared one
HUMAN: recommend bob review whether this overall approach makes sense at all' \
    'Review (advisory): NEEDS WORK
Size: 25 lines / 1 files
Design (advisory): route the expert through the per-expert gate rather than the shared one
Human: recommend bob review whether this overall approach makes sense at all' \
    "$dg_roster" "$dg_meta_small")" "UNANCHORED"
dg_split_card='Review (advisory): NEEDS WORK
Size: 1200 lines / 1 files — over the review bar
Design (advisory): SPLIT -- the gate change and the cache layout change are separable stacks
Human: recommend bob review whether the fused_moe.py split keeps the gate change reviewable'
t "an over-bar PR that routes its design question passes" \
  "$(design_gate 'DESIGN: SPLIT -- the gate change and the cache layout change are separable stacks
HUMAN: recommend bob review whether the fused_moe.py split keeps the gate change reviewable' \
    "$dg_split_card" "$dg_roster" "$dg_meta_big")" "routed"
t "an over-bar PR with an unrouted design question is rejected" \
  "$(design_gate 'DESIGN: SPLIT -- the gate change and the cache layout change are separable stacks
HUMAN: N/A -- nobody else has touched these paths' \
    'Review (advisory): NEEDS WORK
Size: 1200 lines / 1 files — over the review bar
Design (advisory): SPLIT -- the gate change and the cache layout change are separable stacks
Human: N/A -- nobody else has touched these paths' \
    "$dg_roster" "$dg_meta_big")" "UNROUTED-DESIGN"
t "an over-bar PR without a split design is rejected" \
  "$(design_gate "$dg_design" 'Review (advisory): NEEDS WORK
Size: 1200 lines / 1 files — over the review bar
Design (advisory): route the expert through the per-expert gate rather than the shared one
Human: recommend bob review whether the per-expert gate in fused_moe.py holds at TP=8' \
    "$dg_roster" "$dg_meta_big")" "UNSPLIT"

echo "[reviewer roster]"
# The roster is the design gate's ground truth, and two defects found by dry-running 10
# over-bar PRs live here, not in the gate: copilot-pull-request-reviewer "reviews" PRs on
# this repo and rode 3 of those 10 rosters (routing a design question to a bot reads as
# routed and lands in a void), and a PR that is all brand-new files has no git-log
# authors, so it routed nowhere exactly when it was newest. Drive the shipping roster
# block against a fake PR and a fake worktree.
roster_of() {  # <pr_meta.json> <worktree> -> the roster fetch.sh would write
  python3 "$S/triage.py" reviewers "$1" "$2"
}
rr=$(mktemp -d)
git -C "$rr" init -q . && git -C "$rr" config user.email carol@amd.com && git -C "$rr" config user.name Carol
mkdir -p "$rr/sub" && echo x > "$rr/sub/existing.py" && git -C "$rr" add . && git -C "$rr" commit -qm one
git -C "$rr" config user.email 1234+dave@users.noreply.github.com && git -C "$rr" config user.name "Dave D"
echo y >> "$rr/sub/existing.py" && git -C "$rr" commit -qam two
printf '%s' '{"author":{"login":"alice"},"reviews":[{"author":{"login":"copilot-pull-request-reviewer"}},{"author":{"login":"bob"}}],"files":[{"path":"sub/existing.py","additions":1,"deletions":0}]}' > "$rr/meta.json"
t "a bot reviewer never reaches the roster" \
  "$(roster_of "$rr/meta.json" "$rr" | grep -c copilot)" "0"
t "the human reviewer and the path authors do" \
  "$(roster_of "$rr/meta.json" "$rr" | grep -cE '^(bob|Carol|dave)$')" "3"
printf '%s' '{"author":{"login":"alice"},"reviews":[],"files":[{"path":"sub/brand_new.py","additions":900,"deletions":0}]}' > "$rr/meta2.json"
t "an all-new-file PR falls back to the parent dir's authors" \
  "$(roster_of "$rr/meta2.json" "$rr" | grep -cE '^(Carol|dave)$')" "2"
git -C "$rr" config user.email alice@amd.com && git -C "$rr" config user.name "Alice Smith"
echo z > "$rr/sub/author_only.py" && git -C "$rr" add . && git -C "$rr" commit -qm three
printf '%s' '{"author":{"login":"alice","name":"Alice Smith"},"reviews":[{"author":{"login":"alice"}}],"files":[{"path":"sub/author_only.py"}]}' > "$rr/meta3.json"
t "an author-only path falls back to independent parent contributors" \
  "$(roster_of "$rr/meta3.json" "$rr" | tr -d '\r' | paste -sd, -)" "dave,Carol"
rm -rf "$rr"

echo "[derive]"
# Families for a synthetic diff, run through the shipping parse() + derive().
fams() {  # <diff text> -> space-separated family names
  printf '%s' "$1" | python3 -c '
import sys; sys.path.insert(0, sys.argv[1]); import triage
print(" ".join(f for f, _ in triage.derive(triage.parse(sys.stdin.read()))))' "$S"
}
repin='diff --git a/3rdparty/composable_kernel b/3rdparty/composable_kernel
--- a/3rdparty/composable_kernel
+++ b/3rdparty/composable_kernel
@@ -1 +1 @@
-Subproject commit 1111111111111111111111111111111111111111
+Subproject commit 2222222222222222222222222222222222222222
'
docs='diff --git a/docs/ck.md b/docs/ck.md
--- a/docs/ck.md
+++ b/docs/ck.md
@@ -1 +1 @@
-old note
+bumped CK for the new kernel
'
# 3rdparty/ is INFRA: if the repin is not seen first, both of these return infra-only and HK20
# is never selected.
t "a standalone submodule repin selects HK20" "$(fams "$repin")" "submodule-repin"
t "a repin with only docs alongside selects HK20" "$(fams "$repin$docs")" "submodule-repin"
t "docs alone stay infra-only" "$(fams "$docs")" "infra-only"
rules_of() {  # <diff text> <family> -> that family's rules
  printf '%s' "$1" | python3 -c '
import sys; sys.path.insert(0, sys.argv[1]); import triage
print(dict(triage.derive(triage.parse(sys.stdin.read()))).get(sys.argv[2], ""))' "$S" "$2"
}
flydsl='diff --git a/aiter/ops/flydsl/kernels/moe_gemm.py b/aiter/ops/flydsl/kernels/moe_gemm.py
--- a/aiter/ops/flydsl/kernels/moe_gemm.py
+++ b/aiter/ops/flydsl/kernels/moe_gemm.py
@@ -1 +1 @@
-    scale = 1.0 / amax
+    scale = amax if store_divisor else 1.0 / amax
'
# is_kernel() skips FlyDSL, so flydsl-kernel is the only family that can carry A4 there.
t "a FlyDSL kernel edit selects A4" \
  "$(rules_of "$flydsl" flydsl-kernel | grep -ow A4)" "A4"
# Raw-pointer launches live in the wrappers (aiter/ops/flydsl/*.py), which derive `flydsl` but
# not `flydsl-kernel`, so D14 and D13 must reach a wrapper-only diff through `flydsl`.
flydsl_wrapper='diff --git a/aiter/ops/flydsl/qsa_sparse_decode.py b/aiter/ops/flydsl/qsa_sparse_decode.py
--- a/aiter/ops/flydsl/qsa_sparse_decode.py
+++ b/aiter/ops/flydsl/qsa_sparse_decode.py
@@ -1 +1 @@
-    _run_compiled(exe, ptr_arg(q), ptr_arg(out), stream)
+    _run_compiled(exe, ptr_arg(q), ptr_arg(kv_indices), ptr_arg(out), stream)
'
t "a FlyDSL wrapper-only edit selects D14" \
  "$(rules_of "$flydsl_wrapper" flydsl | grep -ow D14)" "D14"
t "a FlyDSL wrapper-only edit selects D13" \
  "$(rules_of "$flydsl_wrapper" flydsl | grep -ow D13)" "D13"

# derive -> verdict -> card: a submodule path has no extension, so unless audit_card counts it
# as a citation, a card that reports HK20 without the rule code (as SKILL.md requires) fails
# with UNREPORTED-FIRE.
card_problems() {  # <diff text> <verdict line> <finding line> -> problem kinds, or "none"
  printf '%s' "$1" | python3 -c '
import sys; sys.path.insert(0, sys.argv[1]); import triage
diff = sys.stdin.read()
_, probs = triage.audit_card(sys.argv[3], sys.argv[2], "", "", diff)
print(" ".join(k for k, _, _ in probs) or "none")' "$S" "$2" "$3"
}
v_red='HK20 FIRE -- 3rdparty/composable_kernel pinned to 2222222 which is on no ROCm/composable_kernel branch'
v_inc='HK20 FIRE -- 3rdparty/composable_kernel could not verify 2222222: fetch failed'
t "a red HK20 finding without the rule code reaches the card" \
  "$(card_problems "$repin" "$v_red" $'\360\237\224\264 3rdparty/composable_kernel is pinned to 2222222, on no ROCm/composable_kernel branch')" "none"
t "an inconclusive HK20 warning reaches the card" \
  "$(card_problems "$repin" "$v_inc" $'⚠️ could not verify 3rdparty/composable_kernel at 2222222 (fetch failed)')" "none"
t "an HK20 FIRE missing from the card is still caught" \
  "$(card_problems "$repin" "$v_red" '')" "UNREPORTED-FIRE"
# Mixed-hex commit SHA (like 1f66d862) must be recognized as concrete evidence
v_hex='HK20 FIRE -- 3rdparty/composable_kernel pinned to 1f66d862 which is on no ROCm/composable_kernel branch'
t "a mixed-hex commit SHA is concrete evidence" \
  "$(card_problems "$repin" "$v_hex" $'\360\237\224\264 3rdparty/composable_kernel is pinned to 1f66d862, on no ROCm/composable_kernel branch')" "none"

# A4 must be selected when a host-side dispatch wrapper adds an activation branch
dispatch_host='diff --git a/aiter/fused_moe.py b/aiter/fused_moe.py
--- a/aiter/fused_moe.py
+++ b/aiter/fused_moe.py
@@ -100,6 +100,8 @@
     if activation == ActivationType.Silu:
         return silu(x)
+    elif activation == ActivationType.Relu2:
+        return relu2(x)
'
t "a host-side activation branch selects A4 via dispatch-change" \
  "$(rules_of "$dispatch_host" dispatch-change | grep -ow A4)" "A4"

# Every rule id derive() can emit must be registered in ALL_RULES. It is read by the
# derivation-failed, diff-too-large and underivable fallbacks -- the moments the full
# catalogue matters most -- and by the rules=N/M denominator. B8 and D12 reached main
# unregistered, and HK4-HK11 had been missing for longer, because nothing compared the
# two lists. Ported from ROCm/ATOM, where this guard was added during the port.
_rule_ids_consistent() {
  python3 - "$S" <<'PYEOF'
import inspect, re, sys
sys.path.insert(0, sys.argv[1])
import triage
src = inspect.getsource(triage.derive)
emitted = set()
# hit("family-name", "A1 B2 ...") -- the rule list is the second argument, and rule ids
# are an uppercase letter run followed by digits, so the fragments a looser pattern
# picked up (IE, ule) cannot match.
for m in re.finditer(r"hit\([^)]*?,\s*.((?:[A-Z]+[0-9]+[a-z]?(?: |(?=.)))+).\)", src):
    emitted |= set(m.group(1).split())
missing = sorted(emitted - set(triage.ALL_RULES.split()))
print("ok" if emitted and not missing else ("empty" if not emitted else "missing:" + ",".join(missing)))
PYEOF
}
t "every id derive() emits is in ALL_RULES" "$(_rule_ids_consistent)" "ok"

echo "[mapping]"
# MAPPING.md is generated; a family or rule added to derive() without regenerating it drifts.
t "MAPPING.md matches \`triage.py mapping\`" \
  "$(python3 "$S/triage.py" mapping | diff --strip-trailing-cr -q - "$S/MAPPING.md" >/dev/null && echo same || echo drift)" "same"

# Exercise the static review fallback with an absent or rejected validation report.
t "rejected validation evidence degrades instead of aborting" \
  "$(bash "$S/_degrade_test.sh" "$S" 2>&1 | tail -1)" "ok"

echo "[citations]"
t "citation checker reports the evidence it checked" \
  "$(bash "$S/_citations_test.sh" "$S" 2>&1 | tail -1)" "ok"

echo "=== $ok green / $bad red ==="
[ "$bad" -eq 0 ]
