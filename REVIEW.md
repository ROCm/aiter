# REVIEW.md — aiter

What a review of an aiter PR is for, written by aiter's code owners. The `review-pr` skill
reads this file first; a human reviewer can use it the same way. It defers to `README.md`,
`CONTRIBUTE.md` and `docs/` for how aiter works and does not restate them. The checks that
turn each line below into a command live in `.claude/skills/review-pr/_rules_data.py`
(family K; each line names its item).

A PR says what changed, why it matters, and which GPUs (gfx942, gfx950, gfx1250, ...), data
types and shapes it affects. A review follows the changed path from the caller through the
Python wrapper and dispatch, the native binding or JIT build, to the kernel that is
selected, and states the test configuration and results it read.

## What failure looks like here

- **Any code**: it is wrong. The code gives a wrong result, crashes, hangs, runs out
  of memory or reads or writes out of bounds, shown at its line, at an input the finding
  names where it can: a tail tile, an empty shard, an odd dimension, an
  architecture-specific limit. The lines below name the failures particular to aiter. (K11)
- **Shared code** (`aiter/jit/core.py` and `aiter/__init__.py`, which every op goes
  through; the shared ops `aiter/fused_moe.py` and its rewrite `aiter/moev2/`, `aiter/mla.py`,
  `aiter/tuned_gemm.py`, `aiter/ops/mha.py`, `aiter/ops/attention.py`,
  `aiter/ops/gemm_op_a8w8.py`,
  `aiter/ops/moe_op.py`, `aiter/ops/quant.py`; headers under `csrc/include/` that many
  translation units include): it grows a field, branch or special case that exists for
  one kernel, one arch, one model or one caller. The new path keeps its state in its own
  module and plugs in through the existing dispatch, and every other caller keeps the
  behaviour it relied on. (K7)
- **Dispatch and backends** (the `aiter/ops/*.py` wrappers, `aiter/tuned_gemm.py`,
  `aiter/fused_moe.py` and `aiter/moev2/dispatch/`, the arch and dtype gates in front of CK, ASM, Triton, FlyDSL and
  HIP kernels): it takes the wrong path. A gate sends some arch, dtype or shape to a
  kernel that does not support it, a new parameter is not threaded to the kernel, or a
  case nobody handles falls back silently to another backend or a slower path. An arch is
  checked by the shared chip-info helpers, not by a string compared against the arch
  name. (K9)
- **Anything that runs on every call, and the memory the PR keeps**: it gets slower or
  larger on the default path. A layout conversion, a host-side sync, a JIT build or a
  tuned-config miss the caller pays on every call or on cold start is part of the cost.
  `.claude/skills/review-pr/references/maintainer-lens.md` §3.4 sets the bar. (K6)
- **Docs, docstrings, comments, `.claude/`, `README.md`, `docs/` and op_tests' help
  text**: it lies. The text that goes false is usually outside the diff, so grep the whole
  tree for each name the PR changes. (K2)
- **Config, env vars and flags** (`AITER_*` env vars, the tuned tables under
  `aiter/configs/`, `aiter/jit/optCompilerConfig.json`, build flags): it misroutes. A
  value sends users down a different path than its name, its docs or its default say, a
  tuned row is keyed on less than the kernel was tuned for, or behaviour changes without
  changing the JIT cache key. (K10)
- **The squash text**: it lies or tells history. A squash merge writes the PR title (or
  the one commit's title) and the commit messages to main, so status, review history,
  `[skip ci]`, and claims false at head land on main. The `## PR Self-Review` section is
  the PR Self-Review check's (its revision line, its answers); that check reports it, so
  it is no K1 finding. (K1)
- **Tests**: they guard nothing. A new guard, dispatch branch or kernel variant that no
  test fails without, on a path a user or caller reaches, where the finding names what
  would go wrong unnoticed without the test; a reference implementation that is a twin of
  the kernel, or runs at a different precision than it; a tolerance loosened with no
  reason; a test that logs its verdict instead of asserting it. A term that is dead or
  repeats another check is no test finding: it is one only where that is itself a bug
  (K11). (K4; whether it ran at this head is K5)
- **Test placement**: a test sits where CI does not run it. CI runs `op_tests/test_*.py`
  and `tests/test_*.py` at the top level, `op_tests/triton_tests/**`, and the files
  `.github/scripts/split_tests.sh` lists from other subdirectories (`op_tests/flydsl_tests/`
  among them); `op_tests/multigpu_tests/` runs only
  with the `ci:multi-gpu` label (the labeler adds it to a PR that changes a file there),
  and a file must run its cases the way CI runs it: the sweep executes `op_tests/test_*.py`
  with `python3` (unless `.github/scripts/aiter_test.sh` lists it for pytest), so one
  written only as `def test_` functions with no `__main__` imports and runs no case, while
  `tests/test_*.py` runs under pytest, which fails a file it collects nothing from. A test does not skip because a GPU or an arch
  feature is missing where CI has one: an arch-bound test asserts the capability. (K13)
- **Callers and consumers**: it breaks code that landed after the PR branched, or a
  downstream that imports aiter. A name, signature, binding, tensor layout or version pin
  the PR changes or removes is still used on the base it merges into -- its branch's
  current tip -- or by ATOM, SGLang or vLLM, whose CI runs on an aiter PR only with the
  `ci:atom`, `ci:atom_full`, `ci:sglang`, `ci:vllm` or `ci:all` label, and vLLM's disagg
  smoke only with `ci:vllm-di` (which `ci:all` does not run). The reverse too: a test,
  path, kernel or config key the PR's added lines select by name that the base tip has
  since removed or renamed breaks once merged. (K3)
- **Lint and format**: it silences a check instead of passing it. A new `# noqa`,
  `# type: ignore`, `# fmt: off` / `# fmt: skip`, or `pyproject.toml` exclude entry added
  so black or ruff pass is a finding; the code changes until black and ruff pass on it.
  (K12)

## How findings are written

- Every finding names `file:line` at the PR head (the file alone for one about the whole
  file; the PR-body sentence; a caller on the base branch at its tip, K3) and what is
  there. A guess from a name is not a finding.
- Name the class, not one instance: list every site with the same shape -- the sibling
  variant of a fixed kernel (`_prefill`, `_decode`, `_v2`, another arch's copy), every
  backend the dispatch reaches -- so all of them get fixed in one round. (K8)
- Read runtime evidence; do not run it. CI logs and test reports are evidence when they
  are for this head, or when the commits since do not touch the path they measure. The
  PR's own numbers -- accuracy, latency, TFLOPS -- are the author's report of a run, not a
  run you read: cite them as author-reported, at the SHA they name. A performance claim
  compares base and head on the same GPU with the same shapes and settings. GPU runs that
  wait for approval (`action_required`: heavy CI starts after a non-author approval) are
  not run yet: that is the PR's state, said once, and no finding asks for them. A job
  whose annotations (`ci/annotations-<job id>.json`) say its runner was lost, shut down
  or cancelled failed for the infrastructure, not the PR: no finding. GPU jobs skipped at
  the heavy CI gate while the PR has no `run-ci` label wait for that approval in the same
  way. (K5)
- Severity: **Important** (🔴/⚠️) is a defect, or a break of a rule above or of a
  `review-pr` rule whose title is marked 🔴 or ⚠️, this PR brings in; a rule's own 📝
  case, or a cost only estimated or an intent asked about with nothing at its line, is
  a Nit. A suspected mechanism is traced to its end before it is filed; where its next
  link is outside what the review can read, the finding asks for that evidence, no guess
  (K5). **Nit** (📝) is a small change worth making; at most three new ones per review
  (one still open from an earlier review stays listed until it is closed).
  **Pre-existing** (`📝 Pre-existing:`) is a defect already on main; it never decides the
  verdict. A sibling of the defect a PR fixes, left unfixed, is the PR's: its fix is
  incomplete (K8).
- Formatting and naming taste are not findings: black and ruff run in CI. An idiom the
  code works with either way (an f-string in a log call, a loop for a comprehension) is a
  Nit at most, never Important, unless its cost lands on a hot path the finding names. A
  suppression that keeps them from flagging a line is a finding. (K12)
- A finding says the trigger, its impact and the next action: what input or GPU hits
  it, what goes wrong, and what the author changes or runs.
- The review's first line is its verdict with a count (`Review: ⚠️ NEEDS WORK — 2
  Important, 1 Nit`), including when there is nothing to fix (`0 Important, 0 Nit`).

## Paths to skip

- Vendored: the submodule `3rdparty/composable_kernel`. Review the pin change instead: a
  pin is to a commit on the upstream repository's branch, never a personal or local
  commit.
- Data: the tuned and untuned tables under `aiter/configs/` (`*.csv`) are reviewed for
  their keys and their effect on dispatch (K10), not row by row.
- Prebuilt: the assembly code objects under `hsa/` (`*.co`). Review the dispatch, the
  config that names them and the test that loads them.
