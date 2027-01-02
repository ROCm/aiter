# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""aiter's review rules as data, one record per rule id: `triage.py expand` injects the
bodies of the rules derived for a PR into its review.

CATEGORIES holds each heading and the text before its first rule (`intro`); RULES each
rule: `id`, `category` (a CATEGORIES key), `title` (its heading line after
`**<id> — `) and `body`, or for a housekeeping row `title`, `trigger` and `flag`.
"""

CATEGORIES = [
    {
        "key": "K",
        "heading": "### K — REVIEW.md checklist",
        "intro": """\
_"Each line of the repo's REVIEW.md, with the place to look and what a hit means."_

These are the classes aiter's reviews are asked about most. Text that lies, K1 and K2, is
a common finding: the squash text and the docs, READMEs and comments a change makes
false. Each item is a look you take and then READ: a `git grep`, a CI log. None of them is
run as a test, and none is settled by a name.
The verdict names what you looked at (`K3 CLEAR -- git grep -n -w get_mla_metadata $(cat
$WORK/base_head.txt): 4 callers, all updated in the diff`).

""",
    },
    {
        "key": "A",
        "heading": "### A — Coverage Gaps",
        "intro": """\
_"Fixed one path; the same bug lives in a sibling."_

""",
    },
    {
        "key": "B",
        "heading": "### B — Silent Bypass",
        "intro": """\
_"The code looks complete but certain inputs silently take the wrong path."_

""",
    },
    {
        "key": "C",
        "heading": "### C — Hardcoded Arch / Dtype Assumptions",
        "intro": """\
_"The constant is correct for gfx942/fnuz; it silently breaks on gfx950 or OCP e4m3."_

""",
    },
    {
        "key": "D",
        "heading": "### D — Uninitialized / Boundary State",
        "intro": """\
_"The code writes or reads memory that was never properly initialized."_

""",
    },
    {
        "key": "E",
        "heading": "### E — Cross-Repo Sync",
        "intro": """\
_"The change is incomplete without a matching update in another repo."_

aiter is consumed by ATOM, SGLang and vLLM. A public op (`from aiter import X`, anything in
`aiter/ops/*.py` or `aiter/__init__.py`) is a contract with code this review cannot see.

""",
    },
    {
        "key": "F",
        "heading": "### F — Resource Duplication",
        "intro": """\
_"The change pins the same data twice on GPU without freeing the original."_

""",
    },
    {
        "key": "G",
        "heading": "### G — Multi-Stream Synchronization",
        "intro": """\
_"Written on stream A, consumed on stream B — no sync between them."_

What to look for: a stream created or handed off (`torch.cuda.Stream(`, `stream=`,
`.record_stream(`, `.wait_stream(`, `hipStreamWaitEvent`), or a tensor produced on one
stream and consumed on another with no stream call in the diff at all.

""",
    },
    {
        "key": "M",
        "heading": "### M — Multi-GPU Tests",
        "intro": """\
_"One process group per world size, dtype and scenario — and CI pays for every one of them."_

CI runs every file under `op_tests/multigpu_tests/` one after another, at its default
arguments, in one 8-GPU job with a 120-minute step timeout (`.github/scripts/aiter_test.sh`,
which also lists the files it skips). Read that script at the head before ruling: the
skip list and the run conditions change.

""",
    },
    {
        "key": "P",
        "heading": "### P — Performance evidence",
        "intro": """\
_"A perf claim is a number someone measured, on a box someone named, against a base someone ran."_

This review runs nothing. A number the PR posts is the author's report (K5): cite it as
such, at the SHA it names. A perf finding with no number behind it is inferred, and is
phrased as a question.

""",
    },
    {
        "key": "T",
        "heading": "### T — Triton / Gluon Kernel",
        "intro": """\
_"The kernel is written in Python, so the C++ rules never look at it."_

These are asked of a product file that imports triton, or that passes a launch knob to a
call (the kernel may be defined elsewhere): `aiter/ops/triton/`, `_triton_kernels/`,
`_gluon_kernels/`, `/gluon/` and anywhere else.

""",
    },
    {
        "key": "Housekeeping",
        "heading": "### Housekeeping (quick scan)",
        "intro": """\

| Check | Trigger | Flag |
|---|---|---|
""",
    },
]

RULES = [
    # ------------------------------------------------------------------ K
    {
        "id": "K1",
        "category": "K",
        "title": "The squash text says something false, or tells history** ⚠️",
        "body": """\
A squash merge writes the PR title and body to main (`gh api repos/ROCm/aiter --jq
.squash_merge_commit_message`). Read `pr_meta.json`'s title and body clause by clause
against the head: every claim (what changed, what is refused, what was measured, which
archs and dtypes, "every"/"all"/"no change") true at head; no status or review-history
prose ("CI pending", "addressed review", "round 3", stale SHAs or commit counts); no
`[skip ci]`; every PR it calls pending still pending
(`https://api.github.com/repos/ROCm/aiter/pulls/<N>`, its `state` and `merged`).
A failure lands on main as its permanent description. The `## PR Self-Review` section
(its `Reviewed revision`, its answers) is the PR Self-Review check's to report: no K1
finding on it. All the false claims of one field -- the title, the body -- are one
finding, each named in it.
→ `⚠️ PR body: "[quote]" is [false at head because file:line / history] — reword to "[proposal]"`

""",
    },
    {
        "id": "K2",
        "category": "K",
        "title": "Text the diff makes false, in it or outside it** ⚠️ (📝 when it changes nothing a user does)",
        "body": """\
For every name, default, flag, env var, refusal, supported arch/dtype or shape limit the
diff changes or removes, run `git grep -n -w <name> <headRefOid>` over the whole tree --
`CLAUDE.md`, `.claude/**`, `.github/instructions/`, `docs/`, `README.md`, the READMEs under
`aiter/`, and the comments and docstrings of files the PR does not touch -- then READ every
hit that is not code, and the comment around every code hit. A sentence that is now false
is the finding; one that only mentions the name is not. A false default, refusal or remedy
a user would follow is ⚠️.
→ `⚠️ [stale file]:[line] says "[quote]", but [changed file]:[line] now [behaviour] — reword it to "[proposal]"`

""",
    },
    {
        "id": "K3",
        "category": "K",
        "title": "Callers on the base tip (the merge target) of what the PR changes** 🔴/⚠️",
        "body": """\
The PR's CI ran on a merge with its base as the base was then; the base has moved, and `git
merge-tree` is clean when nothing conflicts textually. For every def, op, kwarg, field,
C++ signature, pybind binding or name the diff removes or changes, run `git grep -n -w
<name> $(cat $WORK/base_head.txt)` (or grep `$WORK/merge-target/`, checked out there) --
the tip `fetch.sh` read from the API and fetched, not the merge base and never
`origin/main`: a fork's `origin` is the fork, and a stacked PR's base is another branch.
READ each call site -- Python, `csrc/` (`pybind/`, `py_itfs_*`, `rocm_ops.hpp`), tests,
tuners and `aiter/aot/` included. A caller the base gained since the PR branched, still on
the old shape, is the finding. The reverse too: each name the diff's added lines name as
text -- a test id or path a manifest, test list or workflow selects, a kernel, config key
or CSV row a table looks up, an op a registry names -- must still be there at the base
tip (`git grep -n -F '<name>'` in `$WORK/merge-target/`). One the base removed or
renamed since the PR branched breaks once merged: a job that selects nothing, a lookup
that misses.
→ `🔴 [caller]:[line] on the base tip calls [name]([old shape]) but [changed file]:[line] makes it [new shape] — [failure] once merged; update the caller`

""",
    },
    {
        "id": "K4",
        "category": "K",
        "title": "A new guard, branch or wiring no unit test pins** ⚠️",
        "body": """\
For each condition the diff adds on a default path (a dispatch, a refusal, a fallback, a
`getattr` default) and each argument a new call site forwards, name the test that FAILS
without it: one CI runs (K13), skipped nowhere on the archs the condition serves, building
its inputs through the real op rather than a hand-set private field. For each field or
flag a new guard reads, name the production line that writes it (`git grep -n '<field> ='
<headRefOid>`); none, or a constant in every build, means the guard is dead or decided at
load. A test the PR adds holds to the same bar, and passes alone and in any order.
File it only for a condition a user or caller reaches, and say what goes wrong unnoticed
without the test (the input, the wrong result or path). A term that is dead or repeats
another check is no K4 finding; it is one only where that is itself a defect (K11).
→ `⚠️ [file]:[line] [guard] — no test fails without it, so [input] would [go wrong] unnoticed; add one in [test file] that goes through [real op]`

""",
    },
    {
        "id": "K5",
        "category": "K",
        "title": "The evidence is for this head, and a run read is told from one reported** ⚠️",
        "body": """\
Read, do not run. The head's CI evidence is in `$WORK/ci/`, fetched before the review:
`ci/runs.json` lists every run at the head (`headSha`, `workflowName`, `status`,
`conclusion`, `url`), `ci/check_runs.json` every job at the head with its own `head_sha`
and conclusion, and
`ci/failed-<id>.log` the end of each failed run's failed-step log, and
`ci/annotations-<job id>.json` the annotations of each failed, timed-out or cancelled job
that has any. A job whose annotations say its runner lost communication with the server,
received a shutdown signal, or was cancelled for a newer run failed for the
infrastructure, not the PR: say so in `why`, and file no finding against the PR for it.
A run's conclusion is the
workflow's: one whose every job was skipped concludes `success`, so read the job that would
run the test (Aiter Test shards, Triton Test, the downstream `Atom Test` / `Sglang
Downstream` jobs, which are skipped unless a `ci:*` label asks for them: E4); a skipped job
is no evidence, and a run whose `headSha` is not the head is evidence for this head only
where the commits since touch nothing it measures (show it from `range_diff.txt` or `git
diff`). A run still in progress is no evidence either way. An `action_required` run
(awaiting a maintainer's approval) or a `startup_failure` run (it never started) has no
log by design: it is not run, naming its conclusion, never a failed fetch. GPU runs at
`action_required` wait for the heavy CI gate (a non-author approval): that is the PR's
state, not the author's gap -- say it once in `why` and file no finding asking for those
runs. The same holds for GPU jobs `skipped` at the heavy CI gate: heavy CI starts only
once a maintainer applies `run-ci` (a push removes it), so where `pr_meta.json`'s
`labels` hold no `run-ci`, the Aiter Test shards and gate, Triton, OPUS and the other
GPU jobs skipped at this head are waiting for that approval, not skipped by the PR.
Only with `run-ci` on is a needed GPU job that skipped a finding. Only a `failure`
or `timed_out` run whose log is missing or holds a gh error text is a failed fetch: it
is unread. Say each in this ruling's `why`; where a check needed that run and it is
not one waiting for approval, it is a finding asking for it (SKILL.md Step 5).
For each test the PR adds or relies on, confirm from the logs that it ran (not skipped)
where a log shows it; a green job has no log in the run, and its record is what there
is: it shows the job passed, and whether a given test in it runs is read from the code --
where CI picks it up (K13) and no module-level skip -- never a run to ask for. GPU
numbers, accuracy runs and benchmarks the PR posts are the author's report, not a run you
read: cite them as author-reported, at the SHA they name, and check that SHA is the head,
or that `git diff <their-sha> <headRefOid>` does not touch the path they measure. A
`validate-kernel-pr` report is evidence only when its recorded head is this head.
→ `⚠️ [test] did not run in [job] at [head] ([why]) — show a run of it at this head`

""",
    },
    {
        "id": "K6",
        "category": "K",
        "title": "Cost on the default path: host time, memory or a device sync** ⚠️",
        "body": """\
List the functions the diff changes that run on every call of an op with the new feature
off (the Python wrapper, the dispatch in `tuned_gemm.py` / `fused_moe.py` / `ops/*.py`, the
launcher), their call sites, and the memory the diff keeps. Memory held beyond need (a
weight kept beside its shuffled copy, F1; a workspace sized for the largest shape and never
freed) and a D2H sync (`.cpu()`, `.item()`, `.tolist()`, a host read of a device tensor)
on a per-call path are breaks at any size. Host time is the work the diff adds there,
shown at its line (verified, ⚠️): per-call imports, `get_gfx_runtime()` or a config CSV
read on every call instead of once, a kwargs dict built per call, `triton.cdiv` /
`next_power_of_2` on a hot host path, an expensive gate term before a cheap one, a JIT
build key computed per call. A per-step figure is an estimate beside it (per-call cost ×
calls per step), never the claim: where no added work is shown at a line and the only
claim is a cost you estimated, it is an inferred nit asking for one same-GPU A/B (P6).
The bar is `references/maintainer-lens.md` §3.4: an estimated per-call total of about
1 µs or more on an op called every layer is a finding; ns-level work is not.
→ `⚠️ [file]:[line] [runs [work] every call (about [x] µs, estimated) / keeps [memory] / syncs [D2H]] on the default path — [decide it once / free it / drop the sync]`

""",
    },
    {
        "id": "K7",
        "category": "K",
        "title": "Shared code gains one kernel's, one arch's or one caller's state** ⚠️",
        "body": """\
For each field, argument or branch the diff adds to shared code -- `aiter/jit/core.py`,
`tuned_gemm.py`, `fused_moe.py`, `mla.py`, an `aiter/ops/*.py` wrapper many kernels share,
`aiter/utility/`, a header many translation units include -- ask who reads it: `git grep
-n -w <field> <headRefOid>`. Read only by one backend, one arch, one model's shape or one
caller: it belongs in that kernel's module or its tuned config, behind the existing
dispatch (the backend registry, the tuned CSV, the config JSON). Same for a
`getattr`/`hasattr` default only a test stand-in needs (`git grep -n <field> <headRefOid>
-- op_tests tests`): the code reads the field plainly and the stand-in carries it.
(A dispatch that picks the wrong kernel is K9.)
→ `⚠️ [file]:[line] adds [field/branch] to shared [module] for [kernel/arch/caller] only — move it to [module] behind [dispatch/config]`

""",
    },
    {
        "id": "K8",
        "category": "K",
        "title": "The bug is a class: every instance, every path that carries it** ⚠️",
        "body": """\
For each finding and each fix the PR makes, name the shape and find every instance: the
sibling kernels and variants (`_decode` / `_prefill` / `_v2` / `_opt`, `2d` / `3d`), every
backend that serves the same op (CK, ASM, Triton, FlyDSL, HIP), every arch the op serves
(gfx942, gfx950, gfx1250, RDNA), every dtype (bf16, fp16, fp8 fnuz and OCP, mxfp4), and the
fake/meta and AOT copies (D6, D12). `git grep` by the operation, not only the name. A fix
that covers one of N sites is not fixed.
→ `⚠️ [shape] at [file]:[line] also at [site 2], [site 3] — fix every site`

""",
    },
    {
        "id": "K9",
        "category": "K",
        "title": "A dispatch sends some arch, dtype or shape to the wrong kernel, or falls back silently** 🔴/⚠️",
        "body": """\
For each gate the diff adds or changes in front of a kernel (arch, dtype, quant format,
layout, head dim, shape bound, tuned-config lookup, env switch), list the configurations
that reach it and READ which kernel each one calls, on head and on the base tip: every
arch the op serves (gfx942, gfx950, gfx1250, RDNA), every dtype (bf16 / fp16 / fp8 fnuz and
OCP / mxfp4), every backend (CK, ASM, Triton, FlyDSL, HIP). A configuration sent to a
kernel that does not serve it (no code object for that arch, a tile it was not built for),
kept off one it should reach, or dropped to a slow or generic fallback with no log, is the
finding. A tuned-config row that no longer matches the kernel names in the tree, and an
ASM `.co` selected for an arch it was not assembled for, are findings too.
→ `🔴 [file]:[line] sends [configuration] to [kernel] but [kernel] serves only [range] — gate on [condition] / route through [dispatch]`

""",
    },
    {
        "id": "K10",
        "category": "K",
        "title": "A config value, env var or flag routes somewhere its name, doc or default does not say** ⚠️",
        "body": """\
For each `AITER_*` variable, config JSON/CSV field (`aiter/configs/`,
`aiter/jit/optCompilerConfig.json`) or argument default the diff adds or changes, READ its
definition, its doc (the README or `docs/` page that names it: `git grep -n -w <name>
<headRefOid> -- '*.md'`), and every reader (`git grep -n -w <name> <headRefOid>`). The
finding is a value that sends a user down a path its name or doc does not say, a default
that differs between the definition and the doc, a reader that ignores the value on some
path, or a value that changes the built kernel but not the JIT/AOT cache key, so a rebuild
reuses an artifact built for another value. A new permanent env knob is HK9's as well.
→ `⚠️ [file]:[line] [name]=[value] routes to [path], but its [doc/default/cache key] says [other] — [make them agree]`

""",
    },
    {
        "id": "K11",
        "category": "K",
        "title": "The code is wrong: wrong output, a crash, a hang, OOM or lost data** 🔴/⚠️",
        "body": """\
A defect: the code gives a wrong result, raises, hangs, runs out of memory or corrupts
memory, shown at its line -- one this PR brings in 🔴 at an input you name (the 🔴 gate,
SKILL.md Step 5), ⚠️ with no such input; one already on main `pre-existing`, save a sibling
of the defect this PR fixes, left unfixed ("Severity", SKILL.md Step 7.6a). Where a
narrower derived rule names the same defect, "Severity" (SKILL.md Step 7.6a) picks which of
the two it is filed under. The questions of SKILL.md Steps 4-6 and
`references/rule-catalog.md` (int32 offsets at production scale, an out-of-bounds tail
tile, a variable bound on some branches only, a fake op's dtype or shape, a non-contiguous
kernel input, a race on LDS or an atomic on an uninitialised buffer, a symbol that does
not exist) are where such defects are found.
→ `🔴/⚠️ [file]:[line] [what the code does] — at [input] it [wrong output / crash / hang / OOM / corrupt memory] — [fix]`

""",
    },
    {
        "id": "K12",
        "category": "K",
        "title": "A lint or format check is silenced instead of passed** ⚠️",
        "body": """\
aiter's pre-checks run black and ruff (`.github/workflows/pre-checks.yaml`). List every
suppression the diff adds: `git diff <merge-base> <headRefOid> | grep -nE '^\\+.*(# noqa|#
type: ignore|# fmt: (off|skip))'`, and the diff of `pyproject.toml`'s `[tool.ruff]` /
`[tool.black]` sections for a new ignore, `per-file-ignores` or `exclude` entry. A line
that is only moved (the same text removed elsewhere in the diff) is not the PR's, and
suppressions already on unchanged lines are pre-existing. Each added one where the code
could pass the check is the finding: delete an import nothing uses, make a side-effect
import explicit (`importlib.import_module`), use the name, restructure the code. One that
cannot be avoided (a generated table black would reflow, a `torch.ops` registration ruff
cannot see) carries a comment saying why; without it, it is the finding too.
→ `⚠️ [file]:[line] adds [suppression] for [rule] — [change that makes the check pass]`

""",
    },
    {
        "id": "K13",
        "category": "K",
        "title": "A test sits where CI does not run it, or skips for a missing need** ⚠️",
        "body": """\
Read where CI picks tests up, at the head, before ruling -- it changes:
- `.github/scripts/aiter_test.sh`: the Aiter Test sweep runs `op_tests/test_*.py` and
  `tests/test_*.py` at the top level only (`find -maxdepth 1`), minus its `skip_tests`
  list; `.github/scripts/split_tests.sh` adds a hand-listed few from
  `op_tests/flydsl_tests/` and other subdirectories.
- `op_tests/triton_tests/**`: `.github/workflows/triton-test.yaml`.
- `op_tests/multigpu_tests/**`: run only when the PR changes a file there or carries the
  `ci:multi-gpu` label (`.github/workflows/aiter-test.yaml`), minus the script's skip list
  (M1).
For each test file the diff adds or moves, name the job that runs it. One no job runs --
a subdirectory the sweep does not descend into and no list names, a name not matching
`test_*.py`, an entry in a skip list -- is the finding, unless the PR says the code is run
by hand and how. A `test_*.py` written as a `main()` script with no `def test_` / `class
Test` runs in the sweep (it executes the file) but pytest collects nothing from it
(HK12b). The reverse holds too: an `op_tests/test_*.py` of `def test_` functions with no
`if __name__ == "__main__"`, which `aiter_test.sh` does not list for pytest, is executed
with `python3`, imports, and runs no case -- green with nothing tested. No test skips because this GPU, this ROCm or this aiter build lacks a feature
the code under test claims: `importorskip` of aiter / triton / flydsl submodules, a
`hasattr(aiter, ...)` probe, an arch probe (`get_gfx_runtime()`, `gcnArchName`) that
returns early, a `skipif(not torch.cuda.is_available())` in a GPU suite. On the archs the
code serves the test asserts the capability; on others it is marked for that arch, so a
build that lost it fails instead of passing silently.
→ `⚠️ [file]:[line] [test] [is run by no CI job: (why) / skips when (need) is missing] — move it to [where a job runs it] / drop the skip`

""",
    },
    # ------------------------------------------------------------------ A
    {
        "id": "A1",
        "category": "A",
        "title": "Sibling kernel not fixed** ⚠️ (🔴 if in Tier-1/2 backbone)",
        "body": """\
A fix changes an address calculation, bounds check, type widening, or data layout in a
kernel (HIP/CK/ASM launcher, Triton, FlyDSL): find the variants of the changed function in
the same file and its siblings -- names sharing the stem with `_opt`, `_prefill`,
`_decode`, `_prefill_opt`, `_v2`, `_fast`, `_2d`/`_3d` (`git grep -n '<stem>' <headRefOid>
-- <dir>`) -- and READ whether each still carries the line the PR changed. A variant may
legitimately diverge: say why when it does.
Real example (aiter PR 3841): strided q_nope OOB fix applied to the decode kernel;
`_prefill_opt` in the same file had the same bug unfixed. Other pairs seen:
`_moe_gemm_a8w4_decode` / `_moe_gemm_a8w4_prefill`, `mla_decode_fwd` /
`mla_v40_decode_fwd`, `kernel_unified_attention_2d` / `_3d`.
→ `⚠️ [variant] at [file]:[line] still carries [the line the PR fixed] — fix it too or say why it differs`

""",
    },
    {
        "id": "A2",
        "category": "A",
        "title": "Shared path, no cross-model validation** ⚠️",
        "body": """\
Changed code is shared across model families or ops (not one model's or one shape's): is
it validated on all of them -- the op tests of every caller, and the downstream jobs (E4)?
Real example (aiter PR 3891): "please make sure e2e CI passes before changes to common part."
→ `⚠️ [file] is shared by [callers] — show validation on [the ones not run]`

""",
    },
    {
        "id": "A3",
        "category": "A",
        "title": "Activation condition broader than validated scope** ⚠️",
        "body": """\
A new dispatch condition enables a kernel for more archs, dtypes, shapes or models than
the PR tested. Name the configurations the condition admits and the ones the PR's tests
or reported runs cover; the difference is the finding.
Real example (vLLM 16435): FusedMoE activated for the wrong model families; a follow-up
restricting PR was needed.
→ `⚠️ [condition] at [file]:[line] enables [X], validated only on [Y]`

""",
    },
    {
        "id": "A4",
        "category": "A",
        "title": "New feature branch in existing kernel without regression test** ⚠️/🔴",
        "body": """\
A PR adds a new dispatch branch (activation type, dtype, quant path) to an existing kernel
and changes code the old branches also execute: a widened template condition, a narrowed
guard, a refactored shared lambda, a changed scale computation. Check: (1) every shared
constant or condition the PR changes -- does it keep the old value for old inputs? (2)
are existing paths in the PR's tests, or only the new one? (3) for a perf-sensitive
kernel, is there a before/after number on the old paths (P6)?
Severity: 🔴 if a shared constant or condition provably changes behaviour for existing
inputs (wrong scale, skipped reciprocal, dropped bias); ⚠️ if the change is plausibly safe
but untested on old inputs.
FP self-check: a new branch fully gated by `if constexpr(NewFeature)` that touches no
shared code cannot affect old paths; do not fire.
Real examples: aiter PR 5985 widened `kStoreTakesDivisor` to `fp16_t` and broke the
reciprocal scale on gfx942 fp16 MXFP8 quant (scale_err 55/56 groups). aiter PR 5914 added
an optional fp8 Q output via a runtime `nullptr` check instead of a template parameter:
VGPRs rose 96 → 98 at head_size=512 and occupancy dropped 5 → 4 waves/SIMD for every
existing caller; fixed with a `HAS_Q_FP8` template parameter.
→ `🔴/⚠️ new [feature] branch in [kernel] changes shared [code/constant] — show [existing paths] unchanged`

""",
    },
    # ------------------------------------------------------------------ B
    {
        "id": "B1",
        "category": "B",
        "title": "Dispatch gate with unchecked parameter** 🔴",
        "body": """\
New `if/elif/else` branch: for each parameter the branch does not use -- is it
**asserted** (None/zero/default) or **forwarded**? If neither: wrong results, no crash, no
error. Usual suspects: `dropout_p`, `window_size`, `block_table`, `logits_soft_cap`,
`alibi_slopes`, `is_causal`, `sink`, a scale tensor.
Real examples: aiter PR 3576 (`block_table is not None` False-branch computed dense
attention silently); aiter PR 3390 (`is_causal=True` not forwarded: a "fake causal" fmha
passed all CI).
→ `🔴 [param] silently ignored in [branch] at [file]:[line] — assert or forward`

""",
    },
    {
        "id": "B2",
        "category": "B",
        "title": "Triton tl.load / tl.store without mask** 🔴",
        "body": """\
Unmasked load or store when the dim is not a multiple of BLOCK_SIZE: silent garbage read
or a neighbour's memory written, no fault. Common non-aligned dims: `seqlen`,
`vocab_size`, `hidden_dim`, `num_heads`, `head_dim`, `kv_lora_rank`. (T1 is the same
check in the Triton family; file under whichever was derived, once.)
FP self-check: the dim is not padded at allocation, not `tl.cdiv`-tiled with a masked
tail elsewhere, and not guarded by an enclosing mask or a caller-side pad. Name the
concrete non-aligned value.
→ `🔴 tl.load at [file]:[line] has no mask= — reads past the end at [dim]=[value]`

""",
    },
    {
        "id": "B3",
        "category": "B",
        "title": "String dispatch without normalization** ⚠️",
        "body": """\
`quant_type == "per_token"` before normalizing: aliases (`"fp8_per_token"`, `"per-token"`,
`QuantType.per_Token`) silently miss the branch and take the slow or wrong path.
Real example (aiter PR 3981): raw string compare in `parallel_state.py`; alias callers
missed the torch-compile fast path.
→ `⚠️ string dispatch [cond] at [file]:[line] without normalization — aliases fall through to [path]`

""",
    },
    {
        "id": "B4",
        "category": "B",
        "title": "New dispatch value not handled by all paths, no warning** ⚠️/🔴",
        "body": """\
A PR introduces a new routing value to a multi-way dispatch -- a dtype string (`'fp4'`),
an arch (`'gfx1201'`), a layout flag, a constexpr enum value. Every reachable branch must
handle it explicitly, fall through to a documented safe default, or assert/warn before
the wrong branch is reached. `git grep -n` the dispatch variable at the head and READ
each branch.
Severity: 🔴 if the wrong path produces incorrect output silently; ⚠️ if it is a safe but
suboptimal default (generic tiles instead of tuned ones).
Exception: an upstream assert/raise that keeps the value out of the branch.
Real examples: GGUU flag not wired into the gfx950 Triton path (aiter PR 4169); fp4 fell
through to the `in_dtype in ('fp8','int8')` tile table (aiter PR 3941); cross-attention +
mt=1 on gfx1250 reached a heuristic with no gfx1250 kernel for that combo (aiter PR 3939).
→ `🔴/⚠️ [new value] reaches [branch] at [file]:[line], which assumes [old value] — [what goes wrong]; add an assert or explicit handling`

""",
    },
    {
        "id": "B5",
        "category": "B",
        "title": "Triton `tl.constexpr` safety check disabled without invariant proof** ⚠️",
        "body": """\
A `tl.constexpr` bool that gates a validity check (`CHECK_NEG_ONE_SENTINEL`,
`CHECK_BOUNDS`) can be set `False` by a caller. If the invariant the check enforces is not
independently guaranteed on that caller's path, illegal memory access or silent wrong
values result. Find every caller passing `False` (`git grep -n '<NAME>=False'
<headRefOid>`) and name what guarantees the invariant there.
→ `⚠️ [constexpr] disabled at [caller] — name the invariant that guarantees no [invalid value] on that path`

""",
    },
    {
        "id": "B6",
        "category": "B",
        "title": "API propagation incompleteness** 🔴/⚠️",
        "body": """\
When an API surface changes, every downstream receiver must follow; one that does not
silently does the wrong thing.

| Sub-type | What changed | Not updated | Failure | Sev |
|---|---|---|---|---|
| param-discard | new param in signature | function body | value accepted but never used | ⚠️/🔴 |
| param-removed | param removed | call sites (cross-repo if public) | TypeError at call time | 🔴 |
| repr-key | new Gluon/Triton constexpr | kernel repr / cache key | stale JIT binary served | 🔴 |
| arch-discard | arch-specific kwarg | non-target-arch path | kwarg silently discarded | ⚠️ |
| dispatch-silent | multi-backend fallback | caller logging | backend switch with no diagnostic | ⚠️ |
| rename | public symbol renamed | importers (cross-repo if public) | AttributeError | 🔴 |

Severity (param-discard): 🔴 if the param controls output correctness (`expert_mask`,
`q_scale`, `kv_scale`); ⚠️ for a perf knob or an optional feature with a working default.
A public op's rename or removed param breaks ATOM / SGLang / vLLM, not just same-file
callers: apply E1 and E5 too.
Exception: a method override whose base class forces the signature, and whose subclass
rightly ignores the parameter, is a 📝 (a structural discard, not a bug).
FP self-check (rename / param-removed): the old symbol is not kept by a shim in the same
PR -- a same-named wrapper, an alias, or `@compile_ops(..., fc_name='old_name')` keeping
the C++ symbol. aiter PR 4227 renamed `get_mla_metadata_v1` to `_impl` behind such a
wrapper: not B6.
Real examples (param-discard): `v_scale` strides never computed, so `sc_off` indexed
`v_scale_ptr` with k_scale strides (aiter PR 3959); `gate_up` discarded when
`is_guinterleave=False` (aiter PR 4167).
→ `🔴/⚠️ B6-[sub-type]: [what changed] at [file]:[line] — [receiver] not updated — [failure]`

""",
    },
    {
        "id": "B7",
        "category": "B",
        "title": "Over-conservative assert blocks valid shapes** ⚠️",
        "body": """\
`assert M % tileM == 0` (or a similar refusal) when the kernel pads internally and handles
non-aligned inputs: valid shapes are rejected at the Python layer.
Real example (aiter PR 3998): the wrapper asserted alignment; the asm kernel padded.
FP self-check: READ the kernel or its launcher -- does it handle the tail, or does the
assert reflect a real hardware requirement?
→ `⚠️ assert [constraint] at [file]:[line] rejects [shape] that [kernel] handles — relax it`

""",
    },
    {
        "id": "B8",
        "category": "B",
        "title": "FlyDSL buffer or descriptor bound not tied to the tensor's real extent** 🔴",
        "body": """\
`create_buffer_resource(t, max_size=True)` (also `ptr_buffer_resource`,
`make_buffer_tensor`) declares the buffer as large as its allocation. When `t`'s bound
dimension is a runtime extent -- M, token count, `num_valid`, a per-expert count -- the
hardware `num_records` then permits reads past the live data: silent garbage, no fault.
Same defect in `make_tensor_descriptor_2d` with `oob_outer_bound` set and
`oob_inner_bound` not, and in a 32-bit `voffset` that overflows on a >4GB weight.
Find the sites on added lines: `git diff <merge-base> <headRefOid> | grep -nE
'^\\+.*(create_buffer_resource|ptr_buffer_resource|make_buffer_tensor|make_tensor_descriptor_2d)'`.
FP self-check: the bound dimension is not a compile-time constant, not an exact multiple,
not padded by the caller. Weights and caches (`sin_cache`, `cos_cache`, `rms_weight`,
`block_table`, `plan`) are full-size and `max_size=True` is right for them. Name the
runtime value at which the read leaves the allocation.
Real examples: aiter PR 4151 (fixed in 4546) bound per-row `scale_a` with `max_size=True`
while M is ragged; aiter PR 4849 bounded the outer extent of a scale tensor and not the
inner one.
Not D9 (int32 `index * stride` in the code) and not B2/T1 (Triton masks): here nothing
overflows in Python; the read leaves the allocation on the GPU.
→ `🔴 [call] at [file]:[line] binds [tensor] with max_size=True but [dim] is runtime-ragged — reads past the allocation at [value]`

""",
    },
    # ------------------------------------------------------------------ C
    {
        "id": "C1",
        "category": "C",
        "title": "FP8 fnuz check uses arch name** ⚠️",
        "body": """\
`if "gfx942" in arch: treat_as_fnuz()` is wrong: the same arch can have fn and fnuz tensors
in flight. Whether a tensor IS fnuz is `tensor.dtype == fp8_fnuz`; gating a CONVERSION by
arch is fine, inspecting a tensor by arch is not.
Real example (aiter PR 4073): "check _is_fnuz by tensor's DType instead of arch."
→ `⚠️ fnuz check at [file]:[line] uses the arch name — compare tensor.dtype`

""",
    },
    {
        "id": "C2",
        "category": "C",
        "title": "FP8 scale bound hardcoded** ⚠️",
        "body": """\
`fp8_max = 240.0` is right for e4m3fnuz and wrong for OCP e4m3 (448). Derive it with
`get_dtype_max(dtype)`.
FP self-check: a constant on a path already guarded to one dtype/arch is safe there.
Real example (aiter PR 4015): "would break for OCP e4m3 (max=448)."
→ `⚠️ fp8_max hardcoded to [value] at [file]:[line] on a path that serves [dtypes] — use get_dtype_max(dtype)`

""",
    },
    {
        "id": "C3",
        "category": "C",
        "title": "Dtype hardcoded without checking actual tensor** ⚠️",
        "body": """\
A fixed `bf16`, `fp8_e8m0` or similar in a path that handles several configs.
FP self-check: the same hardcode already on unchanged lines of this path is pre-existing;
fire only when it is new, or the path newly serves more than one dtype.
→ `⚠️ dtype hardcoded to [type] at [file]:[line] — derive it from the tensor/config`

""",
    },
    {
        "id": "C4",
        "category": "C",
        "title": "New GPU arch string literal in dispatch condition** ⚠️",
        "body": """\
FP self-check first: `git grep -n "'<gfxNNNN>'" <headRefOid> -- <file>` -- if the same arch
string is already on an unchanged line of the file, do not fire (pre-existing style).
Trigger: a `+` line introduces an arch literal in a dispatch condition (`if arch ==
'gfx1250':`) rather than routing through the kernel registry or a named constant.
Exempt: comments, docstrings, path strings, names imported from a registry, and a
capability guard inside one kernel's own wrapper (aiter PR 3870's `get_gfx() == "gfx1250"`
inside `flydsl_flash_attn_batch_func`; which helper it calls is C5's question).
Real examples: `'gfx1250'` new to `fused_mxfp4_quant.py` dispatch (aiter PR 3937, fire);
`'gfx1201'` added where `'gfx1250'` was already present (aiter PR 3956, skip).
→ `⚠️ new arch literal '[gfxNNNN]' in dispatch at [file]:[line] — route through the registry or a named constant`

""",
    },
    {
        "id": "C5",
        "category": "C",
        "title": "Shared chip_info helpers are the ISA gate** ⚠️",
        "body": """\
Policy: `.github/instructions/aiter-ops-flydsl.instructions.md` (READ it at the head).
Runtime code that asks which GPU it is running on -- wrappers, launchers, kernel or
tuned-config selection, test gates in `main()` -- uses `get_gfx_runtime()`
(`aiter/jit/utils/chip_info.py`). Build-time codegen (`gen_instances`, AOT, module-level
`csrc` selection) uses `get_gfx()`, which follows `GPU_ARCHS` and returns its last entry,
so on a multi-target build it can name an ISA other than the installed one
(`GPU_ARCHS='gfx950;gfx942'` gives `gfx942` on an MI355X). Do not raise mixed-device or
process-global concerns against these helpers.
Only `+` lines count. FIRE when one adds (a) a local ISA probe (`gcnArchName`,
`get_device_properties` read for architecture, a `rocminfo` parse), or (b) `get_gfx()` in a
runtime dispatch path or a test gate. CLEAR only when every added architecture check uses
the helper that fits its context.
→ `⚠️ [file]:[line] [local ISA probe / get_gfx() at runtime] — use get_gfx_runtime() for the running GPU, get_gfx() for build-time codegen`

""",
    },
    # ------------------------------------------------------------------ D
    {
        "id": "D1",
        "category": "D",
        "title": "Atomic reduction on uninitialized buffer** 🔴",
        "body": """\
`atomic_fmax(*ptr, val)` is `*ptr = max(*ptr, val)`: if `*ptr` came from `::empty()` /
`torch.empty`, garbage dominates -- corrupted amax, corrupted FP8 descale, silent wrong
quantization. Same for `atomicAdd` / `tl.atomic_add` accumulation.
Trigger: an atomic accumulate near a non-zeroed allocation; READ where the buffer is
allocated and whether anything zeroes it before the first atomic.
Severity: 🔴 for atomic accumulation; ⚠️ where a zero coefficient cancels the contribution
(still flag: `0.0 × NaN = NaN`).
Real example (aiter PR 4015): "AiterTensor::empty does not zero-initialize... garbage in
v_amax silently corrupts descale."
→ `🔴 [buffer] at [file]:[line] reaches [atomic] without zero-init — allocate with zeros`

""",
    },
    {
        "id": "D1b",
        "category": "D",
        "title": "Python-side UnboundLocalError from conditional assignment** 🔴",
        "body": """\
A variable assigned inside some `if/elif` branches is referenced unconditionally after the
block; `UnboundLocalError` / `NameError` fires only when the skipped branch runs, which
the tests may never do.
Exception: an `else` that also assigns it, or use only inside the assigning branch.
→ `🔴 [var] assigned only in [branch] at [file]:[line] but used at [line] — set a default before the if-block`

""",
    },
    {
        "id": "D2",
        "category": "D",
        "title": "New default path without rollback env-var** ⚠️",
        "body": """\
A new implementation replaces the existing default before wide validation: is there a
way back? Scope: a **temporary rollback kill-switch** for a risky default swap, meant to be
removed once validated -- NOT a permanent feature knob (HK9: aiter rejects those; a MoE
activation knob added in aiter PR 3593 was reverted in 4225). If the safe path can be
derived from dtype/arch/shape, prefer that.
Real example (aiter PR 3266): flydsl sort replaced opus sort; review asked to gate it
behind an env var until validated on broader workloads.
→ `⚠️ [file]:[line] makes [new path] the default with no rollback — add a temporary kill-switch or derive the choice`

""",
    },
    {
        "id": "D3",
        "category": "D",
        "title": "hipBLASLt in shared tuning configs** 🔴",
        "body": """\
Entries added or retuned to select hipBLASLt in shared tuning files (`aiter/configs/`).
Saved solution indices vary across builds; a recorded kernel name does not make them
portable (aiter PR 8166).
→ `🔴 [config]:[line] selects hipBLASLt — hipBLASLt solutions must not be committed to shared configs`

""",
    },
    {
        "id": "D4",
        "category": "D",
        "title": "Invariant reversal without citation** 🔴",
        "body": """\
A documented safety invariant is reversed: an old comment says "must X because Y"; the new
code drops X claiming it is not needed, citing no spec, asm or test.
Trigger: `::zeros()` → `::empty()` / `torch.zeros` → `torch.empty` where the old comment
says "must" / "required" / "read back as zero"; an assert or `AITER_CHECK` deleted or
loosened; `.contiguous()` removed. List every guard the diff deletes (`git diff
<merge-base> <headRefOid> | grep -nE '^-.*(assert|AITER_CHECK|TORCH_CHECK|static_assert|zeros|contiguous)'`)
and for each, find whether it comes back unchanged elsewhere in the diff, comes back
changed (READ the before/after pair: `p != nullptr` becoming `p->size(0) >= n`,
`hidden_size >= (tile_k * split_k) * 2` becoming `hidden_size >= (tile_k * split_k)`), or
is gone.
Real example (aiter PR 4043): old "trailing pad must read back as zero for the asm reader,
so zero-initialise it here" → new "trailing pad is never read by the asm reader, so no
zero-init is needed", no spec cited.
→ `🔴 [operation] at [file]:[line] reverses "[old invariant]" — cite the spec/asm/test that shows it no longer holds`

""",
    },
    {
        "id": "D5",
        "category": "D",
        "title": "Verbatim duplication across backbone files** ⚠️",
        "body": """\
The same fix pasted into two or more Tier 1/2 backbone files with only names changed: each
file's invariants may differ and were not checked independently.
Trigger: near-identical `+` blocks in two backbone files in one diff -- same formula,
same constants, same comment.
→ `⚠️ identical [algorithm] in [file_a] and [file_b] — show it holds in each context, or share one implementation`

""",
    },
    {
        "id": "D6",
        "category": "D",
        "title": "Fake / meta function dtype or shape mismatch** 🔴",
        "body": """\
A `gen_fake` / `_fake` / `abstract_impl` added or changed must return exactly the real op's
dtypes and shapes; torch.compile infers types from it. Also: the real op's return dtype or
arity changes and its fake does not (`git grep -n '<op>_fake\\|gen_fake' <headRefOid>`).
Real example (aiter PR 4110): `fused_allreduce_rmsnorm_quant_fake` returned
`torch.empty_like(res_inp)` (bf16) where the real op returns fp8.
→ `🔴 [fake_fn] return [N] is [dtype/shape] but [op] returns [other] — torch.compile will assert or miscompute`

""",
    },
    {
        "id": "D7",
        "category": "D",
        "title": "New compile_op without fake function** 🔴",
        "body": """\
A new `@compile_ops` / `torch.library.custom_op` with no `_fake` / `gen_fake` /
`abstract_impl`: torch.compile cannot trace it, so it crashes or falls back to eager inside
a compiled region. `git grep -n '<op_name>' <headRefOid>` for its fake.
→ `🔴 [op] at [file]:[line] has no fake implementation — add gen_fake`

""",
    },
    {
        "id": "D8",
        "category": "D",
        "title": "Kernel wrapper missing contiguous check** ⚠️",
        "body": """\
A Python wrapper hands a tensor to a C++/HIP/ASM kernel without `.is_contiguous()` or
`.contiguous()`. A strided caller tensor (slice, `.T`, `expand`, a non-contiguous view)
makes the kernel read wrong addresses, silently. (D14 is the raw-pointer launcher case.)
→ `⚠️ [tensor] reaches [kernel] at [file]:[line] without a contiguity check — assert or make it contiguous`

""",
    },
    {
        "id": "D9",
        "category": "D",
        "title": "INT32 overflow in GPU pointer arithmetic** 🔴",
        "body": """\
A kernel or launcher computes a buffer offset, record count or index in 32 bits when the
product can pass 2^31 at production scale. The trigger is structural, not a name list: a
multiplication feeding pointer or index arithmetic where an operand comes from a
non-`constexpr` (runtime) parameter and no operand is widened to 64 bits (counting a
widening on an earlier line carried in through a local name). `constexpr` tile constants
are bounded and excluded. Earlier name lists (`token_id`, `seq_start`) missed real defects
named `stride_out_batch`, `block_id`, `physical_block`, `context_kv_idx` (aiter PRs 1674,
3541).
READ each such product on the `+` lines of the kernels the PR changes, and name the
production scale at which it passes 2^31 -- `.claude/skills/validate-kernel-pr/production_scale.md`
holds pool sizes and batch limits. `.claude/skills/validate-kernel-pr/scan_index_width.py`
lists candidates over a diff and is optional: a person can run it; its list is candidates,
not verdicts. No production scale past 2^31: clear it and say so.
Real examples: `out_base = token_id * num_heads * head_dim` in int32 (aiter PR 3844); the
forward kernel's `Int32(seq_start) * Int32(K)` while the backward used int64 (aiter PR
4113); `moe_wgrad` (introduced in aiter PR 4978, fixed in 5132).
→ `🔴 [index expr] at [file]:[line] in int32 — widen [operand] to int64 before multiplying by [stride]; overflows at [production scale]`

""",
    },
    {
        "id": "D10",
        "category": "D",
        "title": "FlyDSL compile-and-launch treated as compile-only** 🔴",
        "body": """\
`flyc.compile(exe, *args)` with live device arguments compiles **and launches once**, then
returns the `CompiledFunction`. It launches nothing under `COMPILE_ONLY=1` (it returns
`None`) or when an argument is a CPU tensor or a placeholder.
FIRE when a `+` line (a) calls the returned handle right after `flyc.compile(exe, *args)`
with the same live arguments: two launches, which corrupts a kernel that accumulates,
uses atomics or updates in place; (b) compiles with CPU or placeholder arguments, or
under `COMPILE_ONLY`, on a runtime path and returns without launching: outputs stay
unwritten; (c) calls `flyc.compile` with live buffers on a preload or warm-up path that
must not dispatch (use `tensor_shim._preload_compiled`).
CLEAR: `tensor_shim._run_compiled` / `_compile_and_run` on a cache miss compiles (which
launches) and caches the handle; do not ask for `cf(*args)` there.
→ `🔴 [fn] at [file]:[line] [launches twice / never launches] on [path] — flyc.compile with live device args already launches once`

""",
    },
    {
        "id": "D10b",
        "category": "D",
        "title": "Raw `arith.*` dialect op in new FlyDSL kernel code** ⚠️",
        "body": """\
Only the names in `fx.arith.__all__` (`cmpi`, `cmpf`, the `max`/`min` variants,
`ceildiv`, `shrui`, `fastmath` and its enums) are stable FlyDSL API. A raw `arith.*` op
(`arith.bitcast`) is the upstream MLIR dialect, and one given an fx numeric value fails at
trace time.
FIRE when a `+` line in a FlyDSL kernel calls a raw `arith.*` op not in
`fx.arith.__all__`; ask for the typed form (`fx.Float32(v).bitcast(fx.Int32)`, a Python
operator, `fx.arith.cmpi`), or a comment naming the missing API. Existing raw calls are
pre-existing. Do not ask for `arith.unwrap()`: it keeps the raw op.
→ `⚠️ raw arith.[op] at [file]:[line] — use the typed fx form ([suggestion]) or comment which API is missing`

""",
    },
    {
        "id": "D11",
        "category": "D",
        "title": "Struct field added or removed with a pinned ABI** 🔴",
        "body": """\
A hand-written code object reads a kargs struct by offset; the tree pins those layouts with
`offsetof(` / `static_assert(sizeof(...))` (`csrc/py_itfs_cu/` carries dozens). For each
`struct`/`class` whose fields the diff moves, `git grep -n -E
'offsetof\\(<struct>|sizeof\\(<struct>' <headRefOid>`: pinned, and a field inserted
anywhere but the end shifts every offset after it. The failure is a PR that changes the
layout and leaves the assertions (and the code objects) alone.
FP self-check: appending at the end shifts nothing, and a PR updating the assertions and
rebuilding the code objects is the correct shape. A struct nothing pins is not this rule's.
Real example (aiter PR 5220): two `int`s added between `stride_qo_h` and `stride_kv_page`
of `pa_sparse_prefill_kargs`; `sizeof` 112 → 120, the offsets after it shift by 8, and the
three assertions in the same translation unit fail.
→ `🔴 [field] added to [struct] before [next field] at [file]:[line] — sizeof and the offsets after it shift; rebuild the code objects and update the assertions, or append at the end`

""",
    },
    {
        "id": "D12",
        "category": "D",
        "title": "New FlyDSL runtime contract the AOT pre-compiler was not taught** ⚠️ (🔴 once it forces a cache miss)",
        "body": """\
`aiter/aot/flydsl/` pre-compiles kernel variants by re-deriving the runtime's own
conditions, so it holds a second copy of them. When a PR adds a public definition to a
module AOT imports from and does not wire it in, AOT keeps enumerating the variants it
knew: the cache covers shapes the runtime no longer asks for. The symptom is a miss, a
fallback or the wrong tile, not a crash.
Look: `git grep -n -E '^(from|import) ' <headRefOid> -- aiter/aot/flydsl/` names the
modules and symbols AOT imports. A candidate is a public top-level definition the diff ADDS
in one of those modules that AOT does not import and the diff's AOT hunks never mention.
FP self-check: fire only when the new symbol decides WHICH variant gets built (a tile
resolver, an activation or bias condition, a dtype parse).
Real example (aiter PR 4397, fixed in 4429): `resolve_flydsl_stage1_tile_n` and `_stage2_tile_k`
added together; only stage2 was wired into AOT.
→ `⚠️ [symbol] added to [module], which aiter/aot/flydsl/[file] imports from, and no AOT hunk uses it — AOT enumerates variants the runtime no longer requests`

""",
    },
    {
        "id": "D13",
        "category": "D",
        "title": "Cached FlyDSL handle keyed on less than it was compiled for** 🔴",
        "body": """\
A `CompiledFunction` skips argument checks: between calls only data pointers, scalars and
the stream may change. A cache storing handles -- `tensor_shim._run_compiled` (`exe._cf`,
`specialization_key`), `FastJitLauncher`, a module-level dict -- must key everything else
that changes the compiled kernel or where it runs: the device, each tensor argument's
dtype, rank and unit-stride axis (as `kernels/topk/topk_launch.py:_launch_key` does),
constexpr choices, and mode globals the builder reads.
FIRE when a `+` line adds or changes such a cache, or routes a call through one, and an
input that changes codegen or the device can vary between calls without reaching the key.
Name the input and two calls that would share one handle.
FP self-check: strides other than the unit-stride axis are runtime values in FlyDSL's
layout-dynamic memrefs.
Real examples: aiter PR 5686 (stride pattern keyed out, 63 of 64 rows wrong), aiter PR 6670
(cross-device handle), aiter PR 5795 (BF16 rounding-mode global missing from the key).
→ `🔴 [cache] at [file]:[line] keys [what it keys] but [input] changes the compiled kernel — [call A] and [call B] share one handle`

""",
    },
    {
        "id": "D14",
        "category": "D",
        "title": "Raw-pointer launch without the tensor's contract checked** ⚠️ (🔴 when a named input reads or writes out of bounds)",
        "body": """\
A launcher passing `data_ptr()` / `ptr_arg(t)`, or building a buffer resource, gives the
kernel an address and nothing else. For each tensor added to such a launch: it is on the
launch device and the launch runs under `torch.cuda.device(x.device)`; it has the
`stride(-1)` / `stride(0)` the kernel assumes (`expand` gives stride 0; transposed views);
it meets the alignment of the kernel's vector loads; its length covers the grid; i32
offset products are widened before they reach 2^31 bytes (bytes, not elements).
FP self-check: name the concrete input that breaks; before proposing a tighter bound, name
a legal call it still accepts (an empty shard, a zero-length row, the caller's real layout).
Real examples: aiter PR 5686 (`expand` with stride 0 aborts), aiter PR 6496 (CPU tensors
reaching raw pointers), aiter PR 5626 (odd-stride misalignment). Over-tight checks that
rejected legal calls: aiter PR 6026, aiter PR 6702.
→ `⚠️ [tensor] reaches [kernel] at [file]:[line] as a raw pointer without [check] — [input] [reads/writes] [where]`

""",
    },
    # ------------------------------------------------------------------ E
    {
        "id": "E1",
        "category": "E",
        "title": "New aiter symbol or kwarg without linked consumer PR** ⚠️",
        "body": """\
A new public op, kwarg or changed signature that ATOM, SGLang or vLLM must call to benefit
(or to keep working): does the PR description link the consumer PR, or say none is needed?
A consumer pinned to an aiter release will not see it until one ships.
→ `⚠️ [symbol/kwarg] at [file]:[line] needs a consumer change in [repo] — link it or say none is needed`

""",
    },
    {
        "id": "E2",
        "category": "E",
        "title": "New param with backward-compatible default is dead code** 📝",
        "body": """\
A new param whose default preserves the old behaviour: the fix activates only when a
consumer passes the non-default. Who updates the consumer?
Real example (aiter PR 3773): `max_seqlen=-1` added; the fix never activated until ATOM
passed the real value.
→ `📝 [param] at [file]:[line] is inert until a consumer passes it — is the follow-up tracked?`

""",
    },
    {
        "id": "E4",
        "category": "E",
        "title": "Downstream CI skipped on a change downstream consumes** 🔴",
        "body": """\
aiter's downstream jobs (ATOM, SGLang, vLLM) are skipped by default and run only when a
`ci:*` label asks for them. READ the current label → job → model mapping in
`.github/workflows/atom-test.yaml`, `sglang_downstream.yaml`, `vllm_benchmark.yaml` and
`vllm-disagg-ci-smoke-workflow.yaml` (`ci:vllm-di` only; `ci:all` does not run it) at the
head before naming a label: the roster rotates.
Which label: (1) is the changed kernel reachable from a default dispatch path? A purely
additive, arch-gated kernel no default path reaches is exempt. (2) If reachable, map its
activation condition (arch × dtype × shape × model) to a model. (3) Ask for the minimal
label set that runs that model. If the activation cannot be traced but the diff changes
an mla / fused_moe / attention / quant / gemm / jit-core path, `ci:all`.
Check `ci/check_runs.json`: the downstream jobs `skipped` and the diff touching a
downstream-consumed op is the finding.
Real example (aiter PR 3459): a DeepSeek-V4 MLA decode change passed Aiter Test with Atom
Test skipped and no label; after merge Atom Test went red.
→ `🔴 [op] is consumed by [ATOM/SGLang/vLLM] but its downstream CI is skipped — add [label] and require it green before merge`

""",
    },
    {
        "id": "E5",
        "category": "E",
        "title": "Stable core-API change needs owner sign-off, not just CI + one approve** 🔴",
        "body": """\
Changing the behaviour, signature, default dispatch or numeric semantics of a long-lived,
widely consumed API -- `fused_moe.py`, `mla.py`, `ops/attention.py`, `ops/mha.py`,
`ops/quant.py`, `gemm_op_a8w8.py`, `moe_op.py`, `jit/core.py`, `tuned_gemm.py` -- needs the
path owner's approval, not a single unrelated approve. Purely additive, arch-gated,
behaviour-preserving changes are exempt (E4 step 1).
Who owns it: see `REVIEWERS.md` / `CONTACTS.md` at the head; else the path's top committers
(`git log --format='%an' -- <file> | sort | uniq -c | sort -rn | head`).
Real example (aiter PR 3593): a `fused_moe.py` env knob merged on CI + one approval, then
reverted by a maintainer within the hour.
→ `🔴 [file] is a stable downstream contract — get [owner]'s approval before merge, on top of the downstream CI (E4)`

""",
    },
    # ------------------------------------------------------------------ F
    {
        "id": "F1",
        "category": "F",
        "title": "New weight variant alongside original** ⚠️",
        "body": """\
A new `w13_weight_preshuffled` / `w_quantized` kept as a new attribute beside the original:
both pinned at once doubles HBM for that weight. Is the original freed after the new
variant is made?
→ `⚠️ [new_attr] at [file]:[line] kept beside [original] — doubles HBM; free the original`

""",
    },
    # ------------------------------------------------------------------ G
    {
        "id": "G1",
        "category": "G",
        "title": "Missing HIP/CUDA stream synchronization** 🔴",
        "body": """\
A tensor produced on stream A and consumed by a kernel on stream B with no sync between
them: the consumer reads garbage, silently.
Trigger: a non-default stream, an explicit `stream=` to a kernel, buffers prepared on a
side stream and consumed on the compute stream, an all-reduce or IPC buffer handed between
streams. Check for `wait_stream`, `hipEventRecord` + `hipStreamWaitEvent`, or
`synchronize()` between the last write on A and the first read on B.
→ `🔴 [tensor] written on [stream A] at [file]:[line] and read on [stream B] without a sync — add wait_stream / hipStreamWaitEvent`

""",
    },
    {
        "id": "G1b",
        "category": "G",
        "title": "Blocking queue.get() without timeout in production code** ⚠️",
        "body": """\
`queue.get()` without `timeout=` in a worker thread or process that depends on another
producer (a tuner worker pool, a multi-GPU helper, a communicator): if the producer dies,
the worker blocks forever, no log.
Exception: tests and one-shot scripts where a hang is caught by a timeout.
→ `⚠️ [worker] at [file]:[line] blocks on queue.get() without timeout — add timeout= and handle Empty`

""",
    },
    # ------------------------------------------------------------------ M
    {
        "id": "M1",
        "category": "M",
        "title": "A multi-GPU test's default run starts more than one process group** 🔴/⚠️",
        "body": """\
Each process group costs seconds (spawn the ranks, import aiter, build the groups and the
custom all-reduce IPC buffers). Tests that started one group per world size, dtype or
scenario pushed the multi-GPU job past its timeout on every run of 2026-12-07 and
2026-12-08 (13 runs stopped at 120.2 min). Examples: aiter PR 5799 started 29 groups,
aiter PR 5461 27; aiter PR 7469 made CI run `test_attention_a2a.py` twice with `-w 2 4 8`.
The convention (`aiter/test_common.py`): parse with `add_multigpu_args(parser,
tp_choices=..., dtypes=...)` and read `tps, dtypes = resolve_multigpu_args(args)`; the
default run uses one world size (8 on gfx9, 4 on gfx1250, capped at the GPU count) and one
dtype, and runs every default case inside ONE process group; `--full` runs the sweep; CI
never passes `--full` or a list of world sizes.
For each changed file under `op_tests/multigpu_tests/`, READ the default run: every
`mp.Process` / `Pool` / `spawn` / dist-init call and the loops around it, and whether a
loop is over a name bound from `resolve_multigpu_args` (one item by default). Also READ the
lines the diff adds to `.github/scripts/aiter_test.sh`.
Fire 🔴 when (a) a file this PR adds launches more than once in its default run, (b) the
PR adds such a launch or loop to an existing file, or (c) the PR makes CI pass `--full`, a
list of world sizes, or run the same file twice. ⚠️ when a new file does not use the
helpers, or hardcodes its world sizes or dtypes.
FP self-check: launches already there are a legacy file's, not this PR's; a launch only
under `--full` is not CI's; one `Process` per rank inside `for rank in range(world_size)`
is one group; a `torchrun` test is one group per process; a test whose subject is group
creation (`test_init_dist_env.py`) may need several -- ⚠️ at most.
→ `🔴 [file] default run starts [N] process groups ([launch] in [loop]) — run the default cases in one group, the sweep behind --full`

""",
    },
    {
        "id": "M2",
        "category": "M",
        "title": "No `--full` result in the PR description for a changed multi-GPU test** 🔴",
        "body": """\
CI runs only the default run of each multi-GPU test (M1); nobody else runs the full sweep,
so the author does, and the PR description keeps it.
Trigger: the PR adds or changes a file under `op_tests/multigpu_tests/` that has a
`--full` mode (it uses `add_multigpu_args`). A legacy file with no `--full` runs its whole
sweep in CI; M2 does not apply.
Check `pr_meta.json`'s body and the author's comments in `comments.txt` for `--full`. Fire
when: none mentions it; the command is there with no result (a summary table, pass/fail
per case, or the log tail); the result is for another file; or the run names no GPU and
world sizes, or was taken on another arch than the change targets.
The shape to ask for: aiter PR 8899's description -- `test_fused_ar_rms_lamport.py -t 2 4`
at the default sizes, bf16 and per-token FP8, on MI450X, 156 cells, bitdiff 0.
FP self-check: a change that does not touch what the test runs (a comment, a log string)
needs no new full run.
→ `🔴 no --full result for [file] in the PR description — run python3 [file] --full on [arch] and paste the command, the GPU, the world sizes and the result`

""",
    },
    # ------------------------------------------------------------------ P
    {
        "id": "P1",
        "category": "P",
        "title": "Perf PR without benchmark numbers** ⚠️",
        "body": """\
Trigger words in the title or body: perf, optimize, fuse, faster, improve, +X%, replace
kernel, an OOM fix that changes the algorithm. The description must carry numbers with
units (us, ms, TFLOPS, GB/s, tokens/s, speedup). A screenshot is not a number.
Exception: a PR adding benchmarks or tests for an existing op without claiming a gain.
→ `⚠️ perf claimed — no benchmark numbers with units`

""",
    },
    {
        "id": "P2",
        "category": "P",
        "title": "Benchmark covers only toy shapes** ⚠️",
        "body": """\
Numbers exist but only for M ≤ 256, one token count or one model. Production spans token
counts 1 → 16384 and the shapes of the models downstream serves (DeepSeek, GPT-OSS, Kimi,
Qwen). Confirm the current model shapes from the downstream workflows or a recent
benchmark before saying what counts as production.
→ `⚠️ benchmark missing production shapes — [what is absent]`

""",
    },
    {
        "id": "P3",
        "category": "P",
        "title": "Perf claim not reproducible** ⚠️",
        "body": """\
Missing from the claim: the command or script, the ROCm version, the GPU model, the TP
config, the shapes.
→ `⚠️ perf claim missing reproduction info — [what is absent]`

""",
    },
    {
        "id": "P4",
        "category": "P",
        "title": "TP split shapes not covered** ⚠️",
        "body": """\
A new attention / norm / MoE kernel tested only at the full head or expert count (TP=1).
At TP=4/8 the per-device `num_heads` / expert count is divided; shape math that passes at
H=128 can go out of bounds at H=32.
→ `⚠️ test covers only TP=1 shapes — add num_heads÷TP (e.g. 128→32)`

""",
    },
    {
        "id": "P5",
        "category": "P",
        "title": "Benchmark hides a cost real users pay on every call or cold start** ⚠️",
        "body": """\
The timing window excludes a *recurring* production cost: a first-call JIT compile on a
path not cached across calls, or a setup step on the live stream inside every cold start.
Do NOT fire on a one-time, amortizable setup paid once at model init (weight preshuffle,
weight load, a JIT result cached forever); warm-up iterations before a steady-state loop
are standard. FP self-check: is the excluded cost paid once per deployment (do not fire)
or again on every call / cold start (fire)? If you cannot show it recurs, do not fire.
→ `⚠️ timing window excludes [cost] that recurs per call / per cold start — re-run including it`

""",
    },
    {
        "id": "P6",
        "category": "P",
        "title": "Kernel change whose cost nobody measured** ⚠️",
        "body": """\
P1-P5 grade numbers the PR supplies; none produces a number. A kernel change with no
base-vs-head timing on the same GPU is unmeasured, whatever the correctness evidence says.
What counts: base and head, same box, back to back, same shapes. A head-only number
reproduces the PR's own comparison and cannot show a regression.
`.claude/skills/validate-kernel-pr/` times base against head on one locked GPU (its report's
`stages.perf`); it is a tool a person runs. A report counts only at this head (K5).
Fire when the PR changes runtime kernel code and neither the PR nor a head-matched report
carries a base-vs-head timing; mark perf statements on the card inferred.
FP self-check: no runtime surface changed; or a measurement was posted and you cite it.
→ `⚠️ [kernel] changed and no base-vs-head timing exists — measure [target] on both sides, or mark the perf findings inferred`

""",
    },
    # ------------------------------------------------------------------ T
    {
        "id": "T1",
        "category": "T",
        "title": "`tl.load` / `tl.store` with no `mask`** 🔴 (⚠️ if the bound is provably a multiple of the block)",
        "body": """\
Triton does not bounds-check; an unmasked access at the tail tile reads or writes past the
tensor. Reading garbage is the quiet version; writing corrupts a neighbouring allocation.
FP self-check: masking is unneeded when the axis length is a `tl.constexpr` multiple of the
block, or the pointer arithmetic is clamped (`tl.minimum`, `% n`). Say which; do not fire
on "no mask" alone.
→ `🔴 tl.load at [file]:[line] has no mask; [dim] is not a multiple of [BLOCK], so the last program reads [n] elements past the end`

""",
    },
    {
        "id": "T2",
        "category": "T",
        "title": "`mask=` with no `other=`** ⚠️",
        "body": """\
Masked-off lanes default to zero: fine for a sum, wrong for a max/min reduction (zero beats
a negative running max) and for an accumulator seeded from the load. READ what consumes
the value.
→ `⚠️ masked load at [file]:[line] feeds a max-reduction with no other=-inf; padded lanes win the max`

""",
    },
    {
        "id": "T3",
        "category": "T",
        "title": "`num_warps` / `num_stages` carried over unre-tuned** ⚠️",
        "body": """\
These are per-shape and per-arch: a config tuned on gfx942 is not tuned for gfx950, and
one copied from a sibling kernel with a different BLOCK is not tuned at all. `num_stages`
above what LDS can hold drops occupancy silently. A perf finding: without a base-vs-head
number it is inferred and phrased as a question.
→ `⚠️ num_stages raised to [n] for [kernel] at [file]:[line] with no measurement on [arch] — tuned here or inherited from [sibling]?`

""",
    },
    {
        "id": "T4",
        "category": "T",
        "title": "AMD launch knobs hardcoded across archs** ⚠️",
        "body": """\
`waves_per_eu`, `matrix_instr_nonkdim`, `kpack` set unconditionally: these are
AMD-specific and differ between MI300 and MI355; `matrix_instr_nonkdim` selects an MFMA
shape that must exist on the target arch.
→ `⚠️ [knob]=[n] at [file]:[line] set for every arch; [arch] [does/does not] support it`

""",
    },
    {
        "id": "T5",
        "category": "T",
        "title": "Accumulator precision** 🔴",
        "body": """\
An accumulator left in fp16/bf16 over a long K loop loses the tail of the sum; `tl.dot`
inputs downcast to save registers change the result; on fp8 paths the scale must be
applied in fp32, not after a downcast. Look at `tl.dot(`, `allow_tf32`,
`input_precision`, `acc = tl.zeros(..., dtype=...)`, `acc += `. An upcast on a load or a
store is the right direction, not this rule.
→ `🔴 acc at [file]:[line] declared [dtype] over K=[n] — accumulate in float32 and cast once at the store`

""",
    },
    {
        "id": "T6",
        "category": "T",
        "title": "Grid and `program_id` disagree** 🔴",
        "body": """\
The launch grid is computed on the host and the tile mapping inside the kernel; nothing
checks they agree. A host `cdiv` with a kernel that assumes exact division leaves the tail
tile unprocessed: correct where tests look, wrong in the last block. Check the host grid
expression against every `program_id` axis, including which axis is which after a swizzle.
→ `🔴 grid at [file]:[line] is [expr] but the kernel derives [pid] as [expr]; tiles [range] are never written`

""",
    },
    {
        "id": "T8",
        "category": "T",
        "title": "Launch knob hardcoded in kernel source instead of the config system** ⚠️",
        "body": """\
`waves_per_eu=`, `matrix_instr_nonkdim=`, `kpack=`, `num_stages=`, `num_warps=`,
`num_ctas=` set to a literal in launch code rather than the tuned-config JSON/CSV. The
config system exists so a tuning sweep and the code disagree loudly; a literal in the
source is invisible to the sweep. Config files and `op_tests/` are exempt, and so is a
literal inside a `triton.Config(...)` that IS the tuned table, or a knob read from a
config (`num_warps=config["num_warps"]`).
Real example (aiter PR 5137): `waves_per_eu=2` written into `pa_decode.py`, reverted on
review: "Please change the config file jsons instead of hardcoding it in the code".
→ `⚠️ [knob]=[n] hardcoded at [file]:[line] — move it to the tuned config so sweeps can see it`

""",
    },
    # ------------------------------------------------------------------ Housekeeping
    {
        "id": "HK1",
        "category": "Housekeeping",
        "title": "Temp script committed",
        "trigger": "A file the PR adds that reads as a one-off (a local run, `runperf*.py`, `test_local_*.py`, a probe script, scratch output)",
        "flag": "`⚠️ [file] is a one-off ([what shows it]) — remove before merge`",
    },
    {
        "id": "HK2",
        "category": "Housekeeping",
        "title": "Unrelated files",
        "trigger": "Files with no connection to the PR's purpose",
        "flag": "`⚠️ [file] has no connection to [the PR's purpose] — move it to its own PR`",
    },
    {
        "id": "HK3",
        "category": "Housekeeping",
        "title": "`sys.path` at module level",
        "trigger": "`sys.path.insert(` / `sys.path.append(` on a `+` line in non-test `.py`",
        "flag": "`⚠️ [file]:[line] mutates sys.path — use package imports`",
    },
    {
        "id": "HK4",
        "category": "Housekeeping",
        "title": "kpack:1 in gfx950 config",
        "trigger": "`kpack: 1` in an added YAML/CSV/JSON row for gfx950",
        "flag": "`📝 [file]:[line] kpack:1 on gfx950 is an anti-pattern`",
    },
    {
        "id": "HK5",
        "category": "Housekeeping",
        "title": "N-th op variant",
        "trigger": "The 3rd+ variant of the same op family added as a new function or file",
        "flag": "`📝 [op] gets its [N]th variant — consider one API with a dispatch`",
    },
    {
        "id": "HK6",
        "category": "Housekeeping",
        "title": "No UT for new op",
        "trigger": "A new Triton/HIP/CK/ASM/FlyDSL op and no `op_tests/test_*.py` (or `op_tests/triton_tests/`) test that calls it; a benchmark is not a test",
        "flag": "`📝 new op [op] has no test — add one in the aiter op-test format`",
    },
    {
        "id": "HK7",
        "category": "Housekeeping",
        "title": "TODO/stub in new path",
        "trigger": "`# TODO`, `# FIXME`, `raise NotImplementedError`, lone `pass` on a `+` line inside a new branch",
        "flag": "`⚠️ [location] — incomplete implementation in a new code path`",
    },
    {
        "id": "HK8",
        "category": "Housekeeping",
        "title": "`develop=True` on new op",
        "trigger": "`@compile_ops(..., develop=True)` in added code",
        "flag": "`⚠️ [op] has develop=True, which bypasses the JIT cache — remove it before the op leaves experimental`",
    },
    {
        "id": "HK9",
        "category": "Housekeeping",
        "title": "New permanent env-var knob",
        "trigger": '`os.environ.get("AITER_...` / `os.getenv("AITER_...` on a `+` line that adds a lasting behavioural flag',
        "flag": "`⚠️ new env knob [NAME] — aiter rejects permanent env flags (AITER_MOE_FORCE_BF16_ACT, added in aiter PR 3593, was reverted in 4225); derive it from dtype/arch/shape, or keep it as a documented temporary kill-switch (D2)`",
    },
    {
        "id": "HK10",
        "category": "Housekeeping",
        "title": "Test reference dtype promotion",
        "trigger": "A new test reference promotes to fp32 (a Python float literal like `1.0 + weight`, `.to(torch.float32)`, `.double()`) while the kernel runs in bf16/fp8",
        "flag": "`⚠️ reference [fn] promotes to fp32 — cast back to [kernel dtype] before comparing`",
    },
    {
        "id": "HK11",
        "category": "Housekeeping",
        "title": "New third-party dependency",
        "trigger": "A new package in `requirements*.txt`, `setup.py`, `pyproject.toml`, or a new top-level import of a package that is not a dependency. ROCm system packages (`amdsmi`, `hip`, `rccl`) are not on PyPI: flag those only with no `try/except ImportError` guard and no comment",
        "flag": "`📝 new dependency [pkg] — add it to requirements, or guard the ROCm-only import with try/except ImportError and a comment`",
    },
    {
        "id": "HK12",
        "category": "Housekeeping",
        "title": "New test lands where CI never runs it",
        "trigger": "A new `test_*.py` no CI job picks up (K13 says where to read: `.github/scripts/aiter_test.sh`, `split_tests.sh`, `triton-test.yaml`), or one in a skip list",
        "flag": "`⚠️ [file] is run by no CI job — [why]. Move it to op_tests/ (top level) or op_tests/triton_tests/, or say in the PR how it is run`",
    },
    {
        "id": "HK12b",
        "category": "Housekeeping",
        "title": "New `test_*.py` pytest collects nothing from",
        "trigger": "A new `op_tests/**/test_*.py` written as a `main()` script -- no `def test_`, no `class Test` -- and the PR adds no other collectable test",
        "flag": "`📝 [file] is named like a test but pytest collects nothing from it (check HK12 first)`",
    },
    {
        "id": "HK13",
        "category": "Housekeeping",
        "title": "f-string inside a logging call",
        "trigger": '`logger.<level>(f"...")` or string concatenation as the message, on a `+` line',
        "flag": '`📝 eager f-string at [location] — pass the values to the logger (logger.info("x=%s", x))`: a Nit, its cost is a format per call; ⚠️ only on a per-token or per-launch path, naming it',
    },
    {
        "id": "HK14",
        "category": "Housekeeping",
        "title": "Numeric specifier on a value that can't take one",
        "trigger": "`%d`/`%f` on a `+` line whose argument can be None, a bool or a tuple",
        "flag": '`⚠️ %d/%f on [arg] raises at log time and logging prints "--- Logging error ---" instead of failing — use %s`',
    },
    {
        "id": "HK15",
        "category": "Housekeeping",
        "title": "Logger call wrapped in a debug flag",
        "trigger": "`if DEBUG_MODE:` (or similar) whose body is only logger calls, or a hand-rolled `logger.setLevel(` after import",
        "flag": "`📝 use logger.debug() and AITER_LOG_LEVEL=DEBUG instead of guarding the call; setLevel() after import does not move the handler`",
    },
    {
        "id": "HK16",
        "category": "Housekeeping",
        "title": "`print()` for diagnostics in new test code",
        "trigger": "`print(` on a `+` line in `op_tests/**/test_*.py`",
        "flag": "`📝 [location] prints — assert instead, or use the aiter logger with % placeholders`",
    },
    {
        "id": "HK17",
        "category": "Housekeeping",
        "title": "Root logger reconfigured at import",
        "trigger": "`logging.basicConfig(` on a `+` line outside `__main__`",
        "flag": "`⚠️ basicConfig at import sets the whole process's root logger — use the aiter logger`",
    },
    {
        "id": "HK18",
        "category": "Housekeeping",
        "title": "Failure diagnostics logged below WARNING",
        "trigger": '`logger.info(`/`logger.debug(` on a `+` line reporting a mismatch, NaN, "FAILED", or the detail behind a nearby `assert`',
        "flag": "`⚠️ pytest pins AITER_LOG_LEVEL=WARNING, so this detail is invisible in CI — log it at warning/error, or put it in the assertion message`",
    },
    {
        "id": "HK19",
        "category": "Housekeeping",
        "title": "Test logs its verdict instead of asserting it",
        "trigger": '`if <ok>: log("...pass") else: log("...fail")` with no assert on the same condition',
        "flag": "`⚠️ [test] cannot fail — assert the condition; the log is not a check`",
    },
    {
        "id": "HK20",
        "category": "Housekeeping",
        "title": "Submodule pinned to non-upstream commit",
        "trigger": "The diff changes a `3rdparty/*` submodule pin. Check against the canonical upstream only, never `git branch -r`: (1) the URL from the **base** `.gitmodules` (a head-side URL change is itself a finding); (2) `git -C <sub> fetch --prune --no-tags <url> '+refs/heads/*:refs/hk20/heads/*'`; (3) `git -C <sub> cat-file -e <new-hash>^{commit}`; (4) `git -C <sub> for-each-ref --contains <new-hash> refs/hk20/heads/`. 🔴 only when (2)-(3) succeeded, the repo is not shallow and (4) is empty; a failed fetch, a shallow repo or a missing object is inconclusive",
        "flag": "`🔴 [submodule] pinned to [hash], on no [canonical-url] branch — merge it upstream first, then repin (aiter PR 5708 pinned composable_kernel to a personal commit)` / inconclusive: `⚠️ could not verify [hash] against [canonical-url] ([why]) — confirm it is on an upstream branch before merge`",
    },
]
