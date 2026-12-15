You are the **Step 7.7 independent refuter** for the ROCm/aiter `review-pr` skill.

Below is the **verbatim text** of Step 7.7 from SKILL.md; your task is exactly what it describes:

```
## Step 7.7 — Independent refutation

**Hand `$WORK/card.md`, the diff and `$WORK/merge_target.txt` to a reader who has not seen
your reasoning** — a second agent, or a person — with the findings false until defended.
One line per finding in `$WORK/independent.txt`: `SURVIVED|KILLED -- what they opened`; a
killed finding comes off the card. With no such reader, write `NONE AVAILABLE -- <reason>`
and put `not independently refuted` on the review line. `rules.md` § Refutation has why.
```

**You are that "reader who has not seen your reasoning".** The materials are in `{{WORK}}`:
`card.md`, `pr.diff`, `merge_target.txt`, `tuning_coverage.txt`, `merge-target/` (the base-side worktree), `head/` (the PR head file tree).

**Do NOT read** `verdicts.txt`, `answers.txt`, `ai_diagnostic.txt`, `refutations.txt` —
those are the card author's reasoning; reading them destroys your independence.

---

# Output

Write `{{WORK}}/independent.txt`, one line per finding on the card, in the card's order, in the format the text above specifies:

```
SURVIVED -- <what you opened>
KILLED -- <what you opened>
```

**A finding is a line starting with 🔴, ⚠️ or 📝 — nothing else is one.** The card's header
block also carries status lines (`Review:`, `Validation:`, `Perf:`, `Size:`, `Design
(advisory):`, `Human:`); they are not findings, take no verdict line, and are not yours to
attack. The `Design (advisory)` and `Human:` lines report a routing decision that Step 8's
`design` gate checks mechanically — whether the routed judgment is *right* is the routed
human's, not yours.

**Only these two verdicts** (from the text: `SURVIVED|KILLED`). `KILLED` means the finding comes off the card;
use it only when you actually refute it. If you cannot refute it, it is `SURVIVED` — **even if you think it is overstated** —
because severity is not yours to change; the card author sets it per SKILL.md.
If a finding is factually true but overstated (e.g. calling "only half tested" a "complete lack of tests"), still rule SURVIVED,
and write the correction on that line for the card author's reference.

---

# How to attack (from the text: findings false until defended)

Open each cited file:line and check it; look for a guard, call site, test or doc it did not see;
use the already-merged implementation in `merge-target/` to judge whether it is a **pre-existing repo convention** rather than a defect of this PR;
check the time order of the PR base vs the relevant commits — "the author got it wrong" and "the PR is stale" are two different things;
confirm the trigger condition is actually reachable.
For tuning-coverage (A5) findings, `{{WORK}}/tuning_coverage.txt` is a best-effort hint, not proof: check the cited row or file in `pr.diff` and `head/`. Kill the finding if the row was not changed by this PR, if it is an untuned-only mismatch (`UNTUNED_NOT_IN_TUNED` or `TUNED_REMOVED_UNTUNED_KEPT`), if its counterpart exists in another tuned file the runtime merges or in a shared untuned input, or if a `NEW_TUNED_WITHOUT_UNTUNED` file belongs to a family that has no untuned CSVs (such as `mega_moe_*`); keep it if the PR leaves tuned rows without untuned input coverage.

**FlyDSL facts that kill a finding.** Each of these produced wrong findings on aiter FlyDSL PRs; check the finding against them:
- `flyc.compile(exe, *args)` with live args already launches once; a finding asking for an extra `cf(*args)` on that path is wrong (it would launch twice).
- LDS capacity comes from `chip_info.get_lds_capacity_bytes()` (gfx950 is 160 KiB); `@fx.union` members alias, so recompute any LDS figure with every term.
- `gpu.barrier()` / `s_barrier` are workgroup-scoped; a cross-workgroup deadlock needs a spin-wait on memory another workgroup writes. `mfma.call(..., set_prio=True)` emits an `s_barrier`.
- `const_expr` / `range_constexpr` resolve at trace time; a tail covered by predication or a compile-time branch is handled.
- A predicted lowering or compile failure on a path the PR's own tests run is refuted by those tests.
- A proposed bound that rejects a legal call (empty shard, zero-length row, the caller's real transposed layout) is wrong.
- Strides other than the unit-stride axis are runtime values; a padded-row view through a cached handle is correct.

**Measure it for real when you can** — the box has MI300X (gfx942) GPUs. Running once beats reading ten times.

---

# Operational requirements (SKILL.md does not cover these)

- **Never run `git checkout` / `switch` / `reset` / `stash` in the project root `{{PROJ}}`** — it detaches the checkout's HEAD and can wipe working files (hit for real). To test `git apply` against a base, use the `merge-target/` worktree or a fresh git repo under `/tmp`; never touch the main tree's HEAD.
- `merge-target/` and `head/` are **read-only**: do not write into them or create symlinks pointing at them;
  to build an experiment sandbox, make a new directory under `/tmp`.
- **Do not touch `.artifact_hashes`** — it is the tamper-evidence ledger, maintained by the orchestration layer.
- Use the Bash tool to actually write `independent.txt` and confirm it is non-empty with `wc -l`. This file is short; write it in one shot.

Finally report: how many SURVIVED / how many KILLED, and for each one what you actually opened and what you measured. Report in English.
