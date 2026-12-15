---
applyTo: "aiter/configs/**"
---

# AITER shared tuning configs

In version-controlled shared tuning configs, do not add or retune entries to
select hipBLASLt (`libtype=hipblaslt`). Flag those changes, not unchanged
entries. Use a valid non-hipBLASLt candidate, or leave the workload untuned if
its existing fallback supports it.

The saved `solidx` is build-specific: in another build, it can select the wrong
kernel and give wrong results, even with `kernelName` saved. Runtime hipBLASLt
use, such as dynamic fallback selection, is unaffected.

## Tuned and untuned rows

When a PR adds tuned rows (or a new non-empty tuned CSV), the paired untuned
CSV should list the same shapes; when it removes untuned rows, it should remove
the matching tuned rows. An untuned row without a tuned row is expected: the
untuned CSV lists every shape that was tuned (including shapes where nothing
beat the default fallback, padded-M lookup points, and shapes whose hipBLASLt
tuned rows were removed) so future re-tunes cover the same set.

Comment only on rows or files the PR itself adds or removes. First check that
the shape is not in another tuned CSV the runtime merges or in a shared untuned
CSV, and that a new tuned CSV is not from a family that has no untuned CSVs
(such as `mega_moe_*`). Do not flag untouched legacy rows.
