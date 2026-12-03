#!/usr/bin/env bash
# Runner preflight self-check: run once after the runner is installed to confirm the
# environment a PR review needs is present. All green = @aiter-bot review runs end to end
# on trigger. Fix any red per its hint. Read-only, changes nothing.
#   bash .claude/skills/review-pr/preflight.sh
# Run it as the same user the runner runs as (claude-glm config is per-user).
set -uo pipefail
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # the review-pr skill dir
ok=0; bad=0
chk() { if eval "$2" >/dev/null 2>&1; then echo "  ✅ $1"; ok=$((ok+1)); else echo "  ❌ $1 — $3"; bad=$((bad+1)); fi; }

echo "=== aiter-review-bot runner preflight (user=$(whoami)) ==="

echo "[skill scripts present]"
for s in fetch.sh triage.py render.sh run_one.sh _lib.py _gates.py _collect.py _publish.py _notify.py _apply_refutation.py; do
  chk "$s present" "[ -f '$S/$s' ]" "missing $S/$s"
done

echo "[prompt drift]"
if python3 "$S/check_prompts.py" >/dev/null 2>&1; then echo "  ✅ prompts match SKILL.md verbatim"; ok=$((ok+1)); else echo "  ❌ prompts drifted from SKILL.md — re-copy the quoted sections"; bad=$((bad+1)); fi

echo "[tooling guards]"
st=$(bash "$S/selftest.sh" 2>&1); st_rc=$?
if [ "$st_rc" -eq 0 ]; then
  echo "  ✅ guards hold -- $(printf '%s\n' "$st" | tail -1 | tr -d '=' | sed 's/^ *//')"; ok=$((ok+1))
else
  echo "  ❌ selftest.sh failed — run it directly to see which guard broke"; bad=$((bad+1))
fi
# A check that did not run is not a check that passed. selftest says out loud when it has to
# skip one; suppressing its output here would turn that back into the silent green this whole
# exercise exists to remove.
printf '%s\n' "$st" | grep '⚠' | sed 's/^[[:space:]]*/     /'

echo "[runtime]"
chk "python3 available" "command -v python3" "install python3"
chk "git available" "command -v git" "install git"
chk "curl available" "command -v curl" "install curl"
chk "gh available" "command -v gh" "install GitHub CLI (gh) — fetch.sh Step 1 calls it"
chk "gh knows baseRefOid (recent enough)" "gh pr view --help 2>&1 | grep -q baseRefOid" "gh too old: 'gh pr view --json ...,baseRefOid' fails and fetch.sh aborts at Step 1 (seen on gh 2.23.0). Install a current gh (>= 2.24)."

echo "[headless agent + model endpoint]"
if [ -n "${AITER_REVIEW_AGENT:-}" ]; then
  # Direct-agent mode (what RUNNER-SETUP.md provisions): a standalone claude pointed at an on-box
  # model endpoint. Check exactly what run_one.sh will use, not claude-glm.
  chk "AITER_REVIEW_AGENT runnable ($AITER_REVIEW_AGENT)" "[ -x '$AITER_REVIEW_AGENT' ] || command -v '$AITER_REVIEW_AGENT'" "AITER_REVIEW_AGENT is not executable / not on PATH"
  chk "ANTHROPIC_BASE_URL set" "[ -n \"\${ANTHROPIC_BASE_URL:-}\" ]" "set ANTHROPIC_BASE_URL to the on-box model endpoint (see RUNNER-SETUP.md)"
  if [ -n "${ANTHROPIC_BASE_URL:-}" ]; then
    chk "model endpoint answers ($ANTHROPIC_BASE_URL)" "curl -s -m 8 --noproxy '*' \"\$ANTHROPIC_BASE_URL/v1/models\" | grep -q ." "no model server responding at ANTHROPIC_BASE_URL"
  fi
else
  # Tunnel mode: the claude-glm wrapper resolves a remote GLM.
  chk "claude-glm on PATH" "command -v claude-glm" "install/symlink claude-glm, or set AITER_REVIEW_AGENT + ANTHROPIC_BASE_URL (direct-agent mode)"
  chk "claude-glm has endpoint config" "[ -r \"\${XDG_CONFIG_HOME:-\$HOME/.config}/claude-glm/endpoints.conf\" ]" "this user is missing ~/.config/claude-glm/ (endpoints + ssh key)"
  if command -v claude-glm >/dev/null 2>&1; then
    where="$(timeout 40 claude-glm --where 2>/dev/null | head -1)"
    chk "GLM endpoint resolves" "[ -n '$where' ]" "no endpoint in endpoints.conf can generate a token"
    [ -n "$where" ] && echo "     -> ${where%%$'\t'*}"
  fi
fi

echo "[persistence]"
# Match the runner(s) registered for THIS repo. A box registered for several repos lists
# several units, and a box running several lanes registers one agent each -- so checking
# whichever sorts first can report green for someone else's runner, or vouch for one lane
# while another is a hand-started agent that dies on the next reboot, quietly taking the box
# below the lane count the queue gate quotes. Check EVERY unit. Fall back to the user scope,
# where svc.sh puts it without sudo.
# `show -p Restart` is parsed rather than `--value`, which needs systemd >= 230.
scope=""
svcs=$(systemctl list-unit-files 'actions.runner.*aiter*' --no-legend 2>/dev/null | awk '{print $1}')
if [ -z "$svcs" ]; then
  svcs=$(systemctl --user list-unit-files 'actions.runner.*aiter*' --no-legend 2>/dev/null | awk '{print $1}')
  [ -n "$svcs" ] && scope="--user"
fi
if [ -z "$svcs" ]; then
  echo "  ❌ no runner service for this repo — a hand-started runner dies on the next reboot; the job then sits in 'queued' with no failure and no notification -- install it (sudo ./svc.sh install <user>) and add the Restart=always drop-in (RUNNER-SETUP.md section 5)"
  bad=$((bad+1))
else
  n=0
  for svc in $svcs; do
    n=$((n+1)); echo "     unit: $svc${scope:+ (user scope)}"
    if systemctl $scope is-enabled "$svc" >/dev/null 2>&1 \
       && [ "$(systemctl $scope show -p Restart "$svc" 2>/dev/null | cut -d= -f2)" = "always" ]; then
      echo "  ✅ $svc survives reboot and crash"
      ok=$((ok+1))
    else
      echo "  ❌ $svc — a hand-started runner dies on the next reboot; the job then sits in 'queued' with no failure and no notification -- install it (sudo ./svc.sh install <user>) and add the Restart=always drop-in (RUNNER-SETUP.md section 5)"
      bad=$((bad+1))
    fi
  done
  echo "  runner pool: $n agent(s) registered for this repo"
fi

echo "[publish identity]"
tok=""
[ -n "${AITER_BOT_TOKEN:-}" ] && tok="$AITER_BOT_TOKEN"
[ -z "$tok" ] && [ -n "${AITER_BOT_TOKEN_FILE:-}" ] && tok="$(grep -oE '(ghp_|github_pat_)[A-Za-z0-9_]+' "${AITER_BOT_TOKEN_FILE}" 2>/dev/null | tail -1)"
if [ -n "$tok" ]; then
  who="$(curl -s -m 12 -H "Authorization: token $tok" https://api.github.com/user 2>/dev/null | python3 -c 'import sys,json;print(json.load(sys.stdin).get("login",""))' 2>/dev/null)"
  chk "bot token valid (identity=${who:-?})" "[ -n '$who' ]" "AITER_BOT_TOKEN(_FILE) invalid"
  [ "$who" = "aiter-bot" ] || echo "     ⚠ identity is '$who', not aiter-bot — comments would post as $who"
else
  echo "  ⚠ AITER_BOT_TOKEN / AITER_BOT_TOKEN_FILE not set — the workflow injects it from a secret; export one to verify locally"
fi

echo "=== $ok green / $bad red ==="
[ "$bad" -eq 0 ] && echo "runner ready: @aiter-bot review can run end to end." || echo "fix the red items before triggering."
exit "$bad"
