# Runner setup — aiter-review-bot

The `@aiter-bot review` workflow (`.github/workflows/aiter-review-bot.yml`) runs on a
self-hosted runner labeled `self-hosted, box308`. This is what that runner must provide.
Verify the box with `bash .claude/skills/review-pr/preflight.sh` — it checks every item below
and prints a fix hint for each red. This doc explains how to make those checks pass; it holds
no machine-specific paths (each site fills in its own).

## 1. Register the runner (needs repo admin)

Creating a runner registration token requires **repo admin** on this repository (a `maintain`
or `push` role is not enough — the `registration-token` API returns 403). Either get an admin
to add the runner, or reuse a runner your org already has by giving it the labels above.

Install the runner on a **data volume with room to spare**, not `$HOME` or `/`: each review
checks out the repo and builds two worktrees (~180 MB apiece) under the runner's `_work`, and
a box whose root fs fills up will fail mid-review. Register with the labels `box308`.

To serve several reviews in parallel, register several agents — see section 7.

## 2. Box config via the runner `.env` (loaded into every job)

The workflow's review step sets no environment on purpose, so the box-specific config lives in
`<runner-dir>/.env`, which the GitHub Actions runner injects into every job. Set at least:

    TMPDIR=<data-volume>/tmp                 # review scratch (WORK) lands here, off the root fs
    AITER_REVIEW_AGENT=<path>/claude          # the headless Claude entrypoint for this box
    ANTHROPIC_BASE_URL=http://localhost:30000 # the model endpoint (a local GLM here)
    ANTHROPIC_MODEL=<model>                    # e.g. a local GLM served by the box
    ANTHROPIC_SMALL_FAST_MODEL=<model>         # same model, or the session-title call warns
    PATH=<data-volume>/bin:/usr/local/bin:/usr/bin:/bin   # a gh >= 2.24 must be first (fetch needs baseRefOid)
    GH_CONFIG_DIR=<data-volume>/gh-config      # gh auth stored here, NOT as GH_TOKEN in the env

Optional, and worth knowing before you change one: the review's time budget. A failure message
names whichever of these is the one that actually helps, so follow the message rather than
guessing.

    AITER_AGENT_TIMEOUT=2400   # per agent attempt (40 min). Raising it past the budget below
                               #   makes the budget refuse to start attempts SOONER, not later.
    AITER_RUN_BUDGET=6000      # whole run (100 min), counted from the start of run_one.sh and
                               #   shared by fetch, worker and refuter. Must stay under the
                               #   review job's `timeout-minutes` (120) -- check_prompts.py
                               #   asserts this, because a run killed at the job cap dies with
                               #   no classified status at all.
    AITER_REVIEW_RETRIES=2     # attempts per agent. A timeout is never retried.

Anything set here silently overrides the defaults in `run_one.sh`, and `.env` is not in version
control -- so a value left here outlives the reason it was added. Remove it once the default
covers the case.

## 3. gh auth off the job environment

`fetch.sh` calls `gh` to read the PR. Authenticate it under `GH_CONFIG_DIR` (from a token with
`public_repo` read) rather than exporting `GH_TOKEN`, so the headless review agent never
inherits a token from its environment:

    GH_CONFIG_DIR=<data-volume>/gh-config gh auth login --with-token < token-file

## 4. Bot identity

Set the repo secret `AITER_BOT_TOKEN` to the bot account's PAT (`public_repo`). The workflow
uses it only in the claim and publish steps — never in the review step — so the review agent
cannot read it.

## 5. Keep it running across reboots

Registering a runner does not keep it running. A hand-started runner (`./run.sh`, `nohup`, or a
keeper loop) dies on the next reboot and never comes back — and nothing reports it: with no
runner the job stays `queued` instead of failing, so GitHub sends no notification, and
`_notify.py` cannot help because it only runs *inside* a job that started. This box lost its
runner to a reboot and sat silently offline for days.

Install it as a service instead — the runner package ships the wrapper:

    cd <runner-dir>
    sudo ./svc.sh install <user>    # writes a systemd unit, enabled at boot
    sudo ./svc.sh start

The unit `svc.sh` writes carries no `Restart=`, so it survives a reboot but not a crash. Add a
drop-in for the other half:

    U=$(systemctl list-unit-files 'actions.runner.*aiter*' --no-legend | awk '{print $1; exit}')
    [ -n "$U" ] || echo 'no runner unit yet -- run svc.sh install first'   # else the paths below
                                                                          # become /etc/.../.d
    sudo mkdir -p "/etc/systemd/system/$U.d"
    printf '[Service]\nRestart=always\nRestartSec=10\n' | sudo tee "/etc/systemd/system/$U.d/restart.conf"
    sudo systemctl daemon-reload

Do not hand-roll a unit or a keeper loop: a keeper only restarts what it is pointed at, and it
cannot restart itself.

## 6. Verify

    bash .claude/skills/review-pr/preflight.sh    # all green = @aiter-bot review runs end to end

That includes `selftest.sh`, which holds `run_one.sh` to its guards: a timeout still routes to
`flow` rather than paging the model owner, an attempt that cannot fit the run budget is refused,
and a refuter timeout still publishes the card only by admitting it. Run it directly to see which
guard broke:

    bash .claude/skills/review-pr/selftest.sh

## 7. Scaling to N parallel reviews (a runner pool)

One agent serves one review at a time, and GitHub Actions parallelises across a pool by itself:
every agent registered with the same labels picks up queued `review` jobs as it frees, so N
agents review N PRs concurrently with no workflow change. The per-PR `concurrency` group still
serialises repeat reviews of the same PR, which is correct — two reviews of one PR must not
interleave.

To run N lanes:

1. Register N agents, each in its own directory on the data volume (each agent checks out the
   repo and builds its worktrees under its own `_work`), all with the label `box308`. The
   systemd unit `svc.sh` writes embeds the agent directory, so N installs do not collide.
2. Copy the `.env` (section 2) into each agent directory — the runner reads `<agent-dir>/.env`
   per agent, so a missing one shows up as reviews that fail on that lane only.
3. Set the repo variable `AITER_REVIEW_LANES` to N. The queue gate divides its wait by this
   count; a var left at 1 while N agents serve quotes every requester an N-times-too-long wait
   and refuses work N times too early — silently, from the day the second agent is registered.
4. Re-run `preflight.sh` — it checks every agent's service, not just one.

Capacity, before adding lanes: each concurrent review holds one request slot on the model
endpoint (the worker and the refuter run one at a time), so N lanes must fit the endpoint's
concurrency with headroom — and watch the endpoint's own queue depth as lanes are added,
because a saturated endpoint slows every lane at once. Disk grows linearly too: each agent's
`_work` holds its own checkout and worktrees.

The lanes are isolated by construction: each agent checks out under its own `_work`, the review
scratch is `mktemp`-unique, and the stale-worktree sweep only removes worktrees idle for over a
day — and a review is bounded by its 2-hour job cap.
