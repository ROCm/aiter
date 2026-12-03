<!-- Need a reviewer or stuck? See CONTACTS.md for area owners; CONTRIBUTE.md describes the review process. -->

<!--
CI note:
- Heavy GPU CI (Aiter, Triton, FlashAttention, OPUS) runs after a non-author approval on the current revision.
- Pushing new code may require approval again. Updating the branch with main does not require re-approval unless GitHub dismisses the review.
- ci:* labels select extra suites; they do not bypass the approval gate.
-->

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
