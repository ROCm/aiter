# Reviewing AITER pull requests

Start with the caller and the supported GPUs, data types and shapes. Follow the changed path
through Python dispatch, the native binding or JIT build, and the selected kernel. Run
[`review-pr`](.claude/skills/review-pr/SKILL.md) in a review session for a structured review card.

- **Dispatch and compatibility.** Check every affected backend and fallback. Follow new
  parameters to the kernel and check that existing call sites still get equivalent behavior.
- **Kernel correctness.** Trace bounds, strides, alignment, accumulator initialization and
  synchronization to their callers. Check tail tiles, empty shards, odd dimensions and
  architecture-specific limits wherever callers can reach those cases.
- **Test coverage.** Check which CI shard collects the test and whether it reaches the changed
  dispatch path. Look for a reference that can detect a regression and workloads that exercise
  the changed shapes, data types and GPU families.
- **Performance.** Ask for base and head measurements on the same GPU with matching shapes
  and settings. Include setup or layout conversion in the timing when callers pay that cost
  on the changed path.
- **Consumer compatibility.** Trace changed exported symbols, bindings, layouts and version
  pins through affected consumers. Identify any companion change needed for the new path.

Report each issue with a file, a concrete trigger, its impact and the next action. Use the
separate [`validate-kernel-pr`](.claude/skills/validate-kernel-pr/SKILL.md) skill to produce
GPU evidence. Attach its head-matched report to the review when available.
