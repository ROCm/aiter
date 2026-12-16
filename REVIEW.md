# Reviewing AITER pull requests

Describe what changed, why it matters, and which GPUs, data types, and shapes it affects.
Follow the changed path from the caller through dispatch and the native binding or JIT
build to the selected kernel.

- **Dispatch and compatibility.** Check affected backends and fallbacks. Trace new
  parameters to the kernel and check the behavior existing callers rely on.
- **Kernel correctness.** Check bounds, strides, alignment, accumulator initialization,
  and synchronization. Cover tail tiles, empty shards, odd dimensions, and
  architecture-specific limits where reachable.
- **Test coverage.** Identify the test and CI shard that exercise the changed path.
  Include the affected shapes, data types, and GPU families.
- **Performance.** Compare base and head on the same GPU with matching shapes and
  settings. Include setup or layout conversion when callers pay that cost.
- **Consumer compatibility.** Identify downstream effects of changed exported symbols,
  bindings, layouts, or version pins.

Share the test configuration and results, including any runtime or performance evidence.
Report review findings with a file, a concrete trigger, its impact, and the next action.
