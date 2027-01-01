#!/usr/bin/env python3
"""Report a review that never got a runner.

This is the one failure the in-job notifier cannot reach. With no runner the review job stays
`queued`: run_one.sh never starts, so _notify.py never runs, GitHub sends no failure mail, and
the run reads as "in progress" indefinitely -- this box sat dead for days that way. The job
that runs this script lives on GitHub-hosted infra, so it is alive exactly when the box is not.

Its two silences carry as much weight as its alarm. A false page here would cost exactly what
the mis-triaged GLM pages cost, so it stays quiet when the review has started and when the
runners are merely busy with other reviews.

`issue_comment` workflows only ever run from the default branch, so GitHub will not execute
this on a PR branch -- watchdog_test.py drives it instead, against a fake API and clock.

Usage (from the workflow): python3 .claude/skills/review-pr/watchdog.py
Reads STUCK_MINUTES, PR, GH_TOKEN, AITER_BOT_TOKEN, OWNER_OVERRIDE, and the GITHUB_* that
Actions sets for every step.
"""

import datetime
import http.client
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request

WORKFLOW = "aiter-review-bot.yml"
POLL_SECONDS = 120
PAGE = 100
SOCKET_TIMEOUT = 30
# A read that stalls must not kill the watchdog: a 30s socket timeout did exactly that live
# (2026-12-04, PR#9178) -- TimeoutError straight through _get, the job failed, and the run
# read as a failure while the review it was watching published a green card. Retry a stalled
# or truncated read; a POST is never retried, because a retried comment can land twice.
RETRY_ATTEMPTS = 3
RETRY_BACKOFF = 5


def _minutes_between(start, end):
    """Minutes from one workflow timestamp to the one after it, for timing a completed job."""
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    return ((datetime.datetime.strptime(end, fmt)
             - datetime.datetime.strptime(start, fmt)).total_seconds() / 60.0)


class GitHub:
    """The calls this needs, with no dependency to install on the hosted runner.

    Transport sits behind _get/_post on purpose: the test substitutes those two and everything
    above them -- paging, URLs, which token posts the comment -- is the shipping code.
    """

    API = "https://api.github.com"

    def __init__(self, token, bot_token=""):
        self._token = token
        self._bot_token = bot_token or token

    def _request(self, path, method="GET", body=None, token=None):
        req = urllib.request.Request(
            self.API + path,
            method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"authorization": "token %s" % (token or self._token),
                     "accept": "application/vnd.github+json"})
        attempts = RETRY_ATTEMPTS if method == "GET" else 1
        for n in range(attempts):
            try:
                with urllib.request.urlopen(req, timeout=SOCKET_TIMEOUT) as r:
                    return r.status, json.load(r) if r.status != 204 else None
            except urllib.error.HTTPError as e:
                return e.code, None
            except (OSError, http.client.HTTPException) as e:
                # HTTPError is an OSError too, so it is caught above; what lands here is a
                # transport failure (URLError, a socket timeout, a reset connection) or a
                # response that dies mid-body (IncompleteRead is an HTTPException, not an
                # OSError, so it reaches a retry only by being named here).
                if n + 1 >= attempts:
                    raise RuntimeError("%s %s failed after %d attempt(s): %s"
                                       % (method, path, attempts, e)) from e
                time.sleep(RETRY_BACKOFF)

    def _get(self, path):
        status, data = self._request(path)
        if status >= 400:
            raise RuntimeError("GET %s -> %s" % (path, status))
        return data

    def _post(self, path, body, token):
        # A transport failure here must not crash the watchdog: the alarm is the exit code, and
        # the caller already warns when a post does not land. 0 is "did not land".
        try:
            status, _ = self._request(path, method="POST", body=body, token=token)
        except RuntimeError:
            return 0
        return status

    def jobs(self, repo, run_id):
        return self._get("/repos/%s/actions/runs/%s/jobs?per_page=%d" % (repo, run_id, PAGE))["jobs"]

    def _runs(self, repo, *statuses):
        """Every run of this workflow in the given statuses, not just the first page.

        A batch of reviews queues up as a long list and the API returns the newest first -- so
        the one actually holding the runner is last, and a single page would miss exactly it.
        """
        out = []
        for status in statuses:
            page = 1
            while True:
                batch = self._get(
                    "/repos/%s/actions/workflows/%s/runs?status=%s&per_page=%d&page=%d"
                    % (repo, WORKFLOW, status, PAGE, page))["workflow_runs"]
                out += batch
                if len(batch) < PAGE:
                    break
                page += 1
        return out

    def in_progress_runs(self, repo):
        """Every in_progress run of this workflow. box_busy asks only this: a queued run holds
        no runner, so it cannot be the box working on anything."""
        return self._runs(repo, "in_progress")

    def live_runs(self, repo):
        """Every run holding a real request: in progress, or queued at the hosted runner.

        A queued run of this workflow passed the gate job's `if` -- a comment without the
        trigger phrase skips inside seconds and never waits for a runner -- so every queued run
        is a review request. Ten fired together left eight of them here, invisible to a survey
        that read only in_progress runs, and every gate that did run told its requester 'queued
        behind 1' with six requests ahead of them.
        """
        return self._runs(repo, "in_progress", "queued")

    def recent_review_minutes(self, repo, want):
        """How long the last few completed reviews took, newest first.

        Refused requests conclude successfully too, with no review job to time, so they are
        skipped rather than priced: a run whose review never started says nothing about the
        box's pace.
        """
        out = []
        runs = self._get("/repos/%s/actions/workflows/%s/runs?status=success&per_page=%d"
                         % (repo, WORKFLOW, PAGE))["workflow_runs"]
        for run in runs:
            review = next((j for j in self.jobs(repo, run["id"]) if j["name"] == "review"), None)
            if review is not None and review.get("started_at") and review.get("completed_at"):
                out.append(_minutes_between(review["started_at"], review["completed_at"]))
                if len(out) >= want:
                    break
        return out

    def comment(self, repo, pr, body):
        # Post as aiter-bot, like every other message this workflow sends.
        return self._post("/repos/%s/issues/%s/comments" % (repo, pr),
                          {"body": body}, self._bot_token)


def box_busy(api, repo, own_run_id):
    """Is the box working on some other review? The pool is finite, so waiting behind a full
    one is normal and must not page anyone."""
    for run in api.in_progress_runs(repo):
        if run["id"] == own_run_id:
            continue
        if any(j["name"] == "review" and j["status"] == "in_progress"
               for j in api.jobs(repo, run["id"])):
            return True
    return False


def notice(msg):
    print("::notice::%s" % msg)


def warning(msg):
    print("::warning::%s" % msg)


def failed(msg):
    print("::error::%s" % msg)
    return 1


def stuck_body(mins, owner):
    return (
        "⚠️ **aiter-bot** — no self-hosted runner claimed this review in "
        "%s min, so it has not started. Nothing is wrong with this PR.\n\n"
        "A queued job never fails on its own, so this notice is the only signal: the runner "
        "process is probably not running on the box — see "
        "`.claude/skills/review-pr/RUNNER-SETUP.md` section 5.\n\n"
        "@%s — please check the runner.\n\n"
        "<sub>A queued job expires after 24 h. Re-comment `@aiter-bot review` once it is "
        "back.</sub>" % (mins, owner))


def run(api, env, sleep=time.sleep, clock=time.monotonic):
    raw = env.get("STUCK_MINUTES", "")
    try:
        mins = float(raw)
    except ValueError:
        mins = float("nan")
    # A typo here makes the deadline expire before the first poll, so the loop never runs and
    # the alarm fires at once -- paging the runner owner about a box that is fine. That is the
    # false page this job exists to prevent, so fail as the configuration error it is.
    if not math.isfinite(mins) or mins <= 0:
        return failed("STUCK_MINUTES is not a usable number of minutes: %r" % raw)

    repo = env["GITHUB_REPOSITORY"]
    own_run_id = int(env["GITHUB_RUN_ID"])
    deadline = clock() + mins * 60

    # Poll rather than sleep the whole window: a watchdog that returns as soon as the review is
    # under way does not hold a hosted runner, which matters when a batch of reviews queues up
    # and each one carries its own watchdog.
    saw_review = False
    while clock() < deadline:
        sleep(POLL_SECONDS)
        review = next((j for j in api.jobs(repo, own_run_id) if j["name"] == "review"), None)
        if review is not None:
            saw_review = True
            if review["status"] != "queued":
                return 0                                    # ours started

    # The job this watchdog exists to watch was never in its own run's job list -- a rename, or
    # a matrix that suffixes job names. Treating that as "ours started" would report success
    # forever while watching nothing, so name the problem; it is a workflow-structure fault and
    # not a reason to page anyone about the box.
    if not saw_review:
        return failed("this run has no job named 'review', so the watchdog is watching nothing")

    # Ask about the box only now. Asking inside the loop and returning on the first yes abandons
    # the PR: the runner can die a minute later with nobody left watching, and a queued job
    # never fails on its own.
    if box_busy(api, repo, own_run_id):
        notice("the runners are busy with other reviews; queueing is expected")
        return 0

    # Still queued, with no review running anywhere: nothing is listening for this label.
    owner = (env.get("OWNER_OVERRIDE") or "").strip() or "zufayu"
    shown = int(mins) if float(mins).is_integer() else mins
    status = api.comment(repo, env["PR"], stuck_body(shown, owner))
    if not 200 <= status < 300:
        warning("could not post the stuck-review notice: %s" % status)
    return failed("no runner claimed this review in %s min" % shown)


def main():
    api = GitHub(os.environ["GH_TOKEN"], os.environ.get("AITER_BOT_TOKEN", ""))
    return run(api, os.environ)


if __name__ == "__main__":
    sys.exit(main())
