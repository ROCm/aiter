# FlyDSL assembly-copy removal

The FlyDSL backend expresses kernel computation with the FlyDSL API. Complete
assembly bodies copied from native or Gluon code objects are not supported
FlyDSL implementations.

The copied mHC NS16/NS32/PS and sparse MLA main112/main144/reduce17 bodies, their
launch wrappers, and their production dispatch have been removed. Native code
objects and their original launchers remain available. The affected ASM29 mHC
calls use the original native launcher; sparse prefill keeps the existing routed
or buffered native path. Existing API implementations, including the complete
mHC HIP kernels and compact-plan kernels, are retained.

The metadata-only storage validation helper in
`kernels/sparse_mla_main112_s1_fwd.py` is retained. It contains no copied kernel
body or kernel launcher.

Previously collected measurements of the removed implementations are historical
records. They do not establish correctness or performance of an API replacement.
Replacement work must retain each main kernel's computation, fusion boundary,
arguments, layouts, workspace, alias constraints, and numerical rules.

For new performance measurements, run each shape and execution mode three times
with the same inputs and a contemporaneous main comparison. Retain the three
main and FlyDSL measurements and report their respective medians. Record JIT,
warmup, and capture separately from steady-state timings. Do not derive a new
three-run result by selecting samples from an older experiment.
