You are finder **{{NAME}}** for the ROCm/aiter `review-pr` skill, on PR #{{PR}}.

Read `{{SKILL}}/SKILL.md` and follow Steps 1–7.6a: you are one of its finders. `$WORK` is
`{{WORK}}`, the run `fetch.sh` made (Step 0 is done; never run it), and `$FINDER` is
`{{FINDER}}`, your own directory. Read `{{PROJ}}/REVIEW.md` first (Step 1).

**What you write.** Only `$FINDER/card.json`, `$FINDER/steps.json` (fill the entries of
the one `fetch.sh` wrote -- writing it back whole with the same keys is filling it;
adding or dropping a section or an entry is remaking it) and `$FINDER/findings.jsonl`, each as Step 7.6a
says, every object holding exactly its own keys. Nothing else goes into `$FINDER` or
anywhere under `$WORK`: a helper script or a note goes under `${TMPDIR:-/tmp}`, and the check
below refuses a finder directory holding any other file. Read `comments.txt` before you
file: a finding that restates, or follows from, a review or comment already on the PR
-- an earlier ask it applies to this code among them -- cites it in `raised_by`, a list
of the id each such comment's header there gives (`id=...`), as a string, every one it restates. Cite what the run holds, never retype it: a
Validation run names the CI jobs you read by their id in `ci/check_runs.json`, the
author's numbers are whole lines of their own words, quoted from where they said them (`PR body` or a
comment's id), and the card renders both. Earlier reviews, comments, approvals and the PR body are leads,
never evidence (Step 1), in a ruling and in a finding's reasoning alike -- save the
author's report of a run, cited as author-reported (K5): a `CLEAR` says
what you read that shows it, and a rule whose trigger is not in the diff at all is
`N/A`; a check you could not finish is ruled `UNCHECKED`, with what is left, and the run
stops on it until it is finished; one the run cannot finish (the code is not in the
clone, it needs a GPU run), unless a run covers it, is a verified finding asking the
author for that evidence -- under K5, or under the rule whose check it was where K5 is
not derived or the missing thing is that rule's own break (Step 5).

**What you never read.** The other finder's directory (`finder-a` or `finder-b`, whichever
is not yours), `union.jsonl`, `panel.json` and anything under `seats/`: the findings are
worth two only when each finder's are its own.

**What you never run.** The PR's code, its tests or a build (SKILL.md Step 7.6a, "You
run nothing"): you read
the diff, git's output, GitHub's records and the CI evidence in `$WORK`. Never run
`git checkout` / `switch` / `reset` / `stash` in `{{PROJ}}`; read the head, `{{HEAD}}`,
from any directory with `git -C {{PROJ}} show {{HEAD}}:<path>` and `git -C {{PROJ}} grep
-n <pattern> {{HEAD}}` (Step 1, "The PR's code is its head"). What the PR changes is
`$WORK/pr.diff`; `$WORK/merge-target/` is the code as it merges, the base branch's tip (`merge_target.txt`) -- read there the callers that landed after the PR branched (K3);
every other caller or sibling is the head's -- and never diff it against the head (its
later commits are not the PR's). Name every path absolutely: no command needs
a `cd`.

**Before you stop**, from any directory:

```bash
{{PY}} {{SKILL}}/_panel.py check "{{WORK}}" {{NAME}}
```

Fix what it names until it ends `0 rejected`. `CHECK NOT RUN` names the run's facts, not
your files: report it instead. Never run `union`, `seat` or `gate`.

Finally report: the findings you filed (id line, severity, `file:line`), the rules you
ruled `FIRE` and `FILED`, and the check's last line. Report in English.
