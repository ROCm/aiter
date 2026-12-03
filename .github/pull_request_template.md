<!-- Need a reviewer or stuck? See CONTACTS.md for the contact of each area; CONTRIBUTE.md describes the review process. -->

## Recent CI Update

- Pre-checks and lightweight hygiene checks still run automatically.
- Heavy GPU CI (`Aiter Test`, `Triton Test`, `Flash Attention Integration`, `OPUS Test`) now starts only after a non-author approval on the current PR revision.
- Pushing new code requires approval again; updating from `main` only needs re-approval if it changes the PR head.
- `ci:*` labels request extra suites, but they do not bypass the approval gate. Ignored-path changes skip heavy CI.

<details>
<summary>CI labels and review guide</summary>

**Heavy CI behavior**
- Before the latest revision is approved, gated GPU workflows stop at the CI gate and do not consume GPU runners.
- After a non-author approves the current revision, the approval event can start the gated heavy workflows.
- Pushes to `main`, scheduled runs, and manually dispatched workflows keep their normal behavior.

**Common CI labels**

| Label | Tests |
|-------|-------|
| `ci:mi300x` | Run Aiter standard tests on MI300X in PRs; main branch always runs them |
| `ci:gfx1250-ffm-triton` | Run the five-shard gfx1250 FFM Triton test suite |
| `ci:triton-300x` | Run an additional Triton test job on MI300X in PRs; added automatically when gfx942 configs change |
| `ci:triton-355` | Run the full Triton test suite on MI35X, not only the tests the change affects |
| `ci:windows` | Windows JIT op smoke test on the Radeon R9700 ROCm runner |
| `ci:multi-gpu` | Aiter multi-GPU tests on the 8-GPU runner |
| `ci:sglang` | SGLang integration tests: DeepSeek-R1-MXFP4 accuracy, Qwen 3.5 accuracy |
| `ci:atom` | ATOM benchmark: DeepSeek-R1-0528, GPT-OSS-120B |
| `ci:atom_full` | ATOM accuracy suite for PR and main models from ATOM `models_accuracy.json` |
| `ci:vllm` | vLLM benchmark: DeepSeek-V4-Pro, MiniMax-M3-MXFP4 |
| `ci:all` | All standard extended tests except `ci:atom_full` |

Only add `ci:atom_full` for FlyDSL or Triton upgrades.

**Review and labels**
- One backend per PR: `[Triton/Gluon]`, `[HIP]`, `[ASM]`, `[CK]`, `[OPUS]`, or `[FlyDSL]`.
- Component title tags and labels are synced from changed files; `ci:*` and other human labels are left alone.
- Add `no-auto-title` to keep the title untouched.
- Need a reviewer or stuck? See `CONTACTS.md`, `CONTRIBUTE.md`, and `REVIEWERS.md`.

</details>

## Summary

<!-- Briefly describe what this pull request changes. -->

## Motivation

<!-- Why is this change needed? What is insufficient about the current behavior? -->

## Changes

<!-- List the main changes and their impact on existing code or users. -->

-

## Performance (if applicable)

<!-- Required for kernel/performance changes. State the hardware and exact workload/configuration. Delete this section only when performance is not applicable. -->

| Hardware | Workload/configuration | Before | After | Change |
|----------|------------------------|--------|-------|--------|
|          |                        |        |       |        |

## Testing

<!-- Check applicable items and explain any important unchecked item in "Validation and unverified scope" below. -->

- [ ] Unit tests added or updated
- [ ] Performance benchmarks run
- [ ] Tested on MI250X
- [ ] Tested on MI300X

## Documentation

- [ ] Docstrings updated
- [ ] User guide updated
- [ ] Performance guide updated
- [ ] No documentation change is needed, with the reason stated below

## Dependencies

- [ ] No new third-party dependencies added
- [ ] New dependencies are listed and justified below

## Breaking Changes

<!-- List breaking changes and the migration path. Write "None" when there are none. -->

## PR Self-Review

### Reviewed revision

<!-- Paste the current head SHA shown in the automated PR Self-Review comment. -->

### Behavior and intent

<!-- What behavior changes, and why is the existing behavior insufficient? -->

### Validation and unverified scope

<!-- Include commands, hardware/configuration, results, and what remains unverified. -->

### PR-specific question

<!-- Answer the path-specific question from the automated PR Self-Review comment. -->

### Changed op tests

<!-- For every changed op_tests/ file, state what behavior it covers and why it is not redundant. Write "None" when no op test changes. -->
