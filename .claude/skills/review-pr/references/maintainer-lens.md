# The maintainer's lens

The judgement standard `SKILL.md` applies, distilled from what aiter's maintainers have
written on aiter PRs and from the misses earlier reviews logged. It keeps section 3 under
its own number; K6 (`_rules_data.py`) and `REVIEW.md` point at its §3.4. Where it and
`rule-catalog.md` differ, the lens wins; where it and SKILL.md or a rule body
(`rules_expanded.txt`) differ, they win. It says what to look for; whether and how a
finding is filed -- class, severity, basis, evidence -- is SKILL.md's (Steps 5-7.6a).

## 3. The maintainer's lens

Work through every subsection. Each item is something a maintainer has written on an
aiter PR, or a defect an earlier review missed.

### 3.1 Where the code belongs (most frequent)
- **Arch and capability decisions go through the shared helpers** in
  `aiter/jit/utils/chip_info.py`, not a string compared against the arch name in each
  op. A capability (fnuz fp8, an MFMA shape, the LDS size) is asked as a capability.
- **One public API per op; the backend is aiter's choice behind it.** A caller does not
  pick between CK, ASM, Triton and FlyDSL by hand: the wrapper's dispatch or the tuned
  table does. A new backend for an existing op plugs into that dispatch, not a parallel
  entry point.
- **No kernel-, arch- or caller-specific branch in shared code** (`aiter/jit/core.py`,
  `fused_moe.py`, `moev2/`, `tuned_gemm.py`, the headers under `csrc/include/`). It goes in the
  kernel's own module, its config row or its own wrapper.
- **The Nth variant of an op family** (`_v2`, `_opt`, `_fast`, another dtype copy) asks
  whether a unified API with a parameter would do (HK5).
- **A production kernel lives in its op's directory** with its test under `op_tests/`,
  not in a benchmark or a script.

### 3.2 Reuse what is already there
- The repo usually has the helper: dtype aliases (`aiter.dtypes.fp8`), chip info, the
  JIT build helpers, `aiter.test_common` (`checkAllclose`, `run_perftest`), the
  multi-GPU test helpers (`add_multigpu_args`, `resolve_multigpu_args`). Point at it with
  a file:line.
- One place for one fact: a tuned table per op, not a second hand-written dispatch table
  beside it; one env var per knob.
- Fold duplicated branches and duplicated guards into one; verbatim duplication across
  backbone files is D5.

### 3.3 Root cause, not patch
- Fix it, not a workaround for the special case: a fix applied to the decode kernel is
  also checked against `_prefill`, `_opt`, `_v2` and the other arch's copy (A1).
- A guard with no measurement and no mechanism behind it ("only on gfx950 to be safe")
  is itself an untested change: it turns a path off where it may be most used. Ask for
  the measurement or the mechanism.
- Fallbacks: an unsupported case falls back to exactly what ran before the PR, and says
  so (a warning or an assert), never silently to a slower or different backend (B4).
- An over-conservative assert that blocks valid shapes is a defect too (B7).
- Before accepting a workaround for a compiler, CK or Triton bug, check whether the
  pinned version already fixed it, and name the upstream issue either way.

### 3.4 Performance: no lost perf, cost is cost
No lost perf on the default path. Memory (doubled weights, workspaces, caches that grow)
and host-device syncs are findings at any size. Host time is held to one threshold (K6
points here): a per-call host cost on a default path -- the op's Python wrapper, its
dispatch, a tuned-table lookup, a layout conversion -- is a finding when its estimated
per-call total is about 1 µs or more on an op called every layer; ns-level work is not
raised. The finding is the added work shown at its line, the estimate beside it (K6); a
cost with no added work shown is only a question asking for one same-GPU A/B. None of
these is weighed against whether it is "worth it":
- Host-device syncs: `.item()`, `.cpu()`, `.tolist()`, a Python read of a GPU tensor in
  the wrapper.
- Per-call allocation: `torch.zeros` / `torch.empty` of a workspace on every call where a
  cached buffer would do; `torch.zeros` where `torch.empty` is safe (and the reverse:
  `empty` where an atomic or a padded tail reads it is D1).
- Copies: a `.contiguous()`, `.clone()` or `.to()` a kernel does not need; a layout
  conversion the caller pays on every call that the benchmark leaves out (P5).
- Doubled memory: a new weight variant (`_preshuffled`, `_quantized`) kept alongside the
  original (F1).
- JIT and caches: a build or a compile on the first call of every new shape in serving; a
  per-shape cache that never evicts; a JIT cache key that misses an input, so a stale
  module is loaded.
- Tuned tables: a shape that misses the table falls to a default kernel; a new kernel
  that wins only on the shapes benchmarked and loses on the rest.
- A perf claim comes from measuring that exact change: base and head on the same GPU,
  the same shapes, dtypes and settings, back to back; `aiter.test_common.run_perftest`
  for kernels. Production shapes, not only M≤256 or one token (P2); the TP-split head
  counts (P4); the setup or conversion real callers pay inside the timing (P5). A number
  you cannot trace to an output or to the author's report of a run is `[unverified]`.

### 3.5 Hardcoded dtype, arch and constants
- `torch.float8_e4m3fn` → `aiter.dtypes.fp8`, so gfx942 (fnuz) works; whether a tensor is
  fnuz is read from its dtype, not the arch name (C1); 448 is not the fp8 max on gfx942
  (C2).
- A dtype fixed in the wrapper or the kernel (`bf16` assumed, `fp8_e8m0` assumed) is
  derived from the tensor (C3).
- A new arch string literal in a dispatch condition (`if arch == "gfx950"`) is a
  capability check through the chip-info helpers (C4, C5).
- `get_gfx_runtime()` for dispatch, the build arch only for codegen.
- Hardware tile constants (MFMA M/N/K), block sizes and thresholds are named, with their
  derivation or tuning basis.

### 3.6 Semantics, not coincidental numbers
- Tokens vs rows vs requests, per-rank vs global heads, page size vs tile size: different
  units even when equal today. An argument that holds only because a ratio is 1 is not
  an argument -- ask for the conversion and a test where it is not 1.
- EP shards experts, TP shards weight matrices: the denominator is the parallelism degree
  of the dimension being split.
- Names that mean the same thing are one name; a name whose behaviour changed in the diff
  is renamed in the same PR.

### 3.7 aiter correctness traps (when the diff touches the area)
- **Bounds**: tail tiles, empty shards, odd dimensions, `M=0`; a Triton `tl.load` /
  `tl.store` with no mask (T1) or a mask with no `other=` (T2); a FlyDSL buffer
  descriptor whose bound is not the tensor's real extent (B8).
- **Addressing**: int64 for index products at long context or large batch (D9);
  `buffer_load` reaches base + 4 GiB only.
- **Initialization**: an atomic reduction into a buffer from `torch.empty` (D1); a
  zero-init removed without citing the invariant that made it safe (D4).
- **Accumulators**: fp32 accumulation for bf16/fp8 inputs; a reduction order that makes
  results batch-dependent (T5).
- **Fake functions**: a new `@compile_ops` has a fake/meta function whose dtype and shape
  match the real op (D6, D7).
- **Contiguity and strides**: a raw-pointer launch checks the tensor's contract --
  contiguous, dtype, device, shape -- or a named input reads out of bounds (D8, D14).
- **FlyDSL**: compile-and-launch is not compile-only (D10); new kernel code uses the
  FlyDSL wrappers, not a raw `arith.*` op (D10b); the AOT pre-compiler is taught a new
  runtime contract (D12); a cached handle is keyed on everything it was compiled for
  (D13).
- **ABI**: a struct whose layout is pinned (a `static_assert` on its size or offsets, a
  layout an ASM kernel reads) does not gain or lose a field silently (D11).
- **Streams**: work on a side stream is synchronized before its result is read (G1).
- **Multi-GPU tests**: one process group per default run, and the PR reports a `--full`
  result for a changed multi-GPU test (M1, M2).
- **Mixed fp8 dtypes**: a kernel taking both fn and fnuz inputs dispatches on dtype
  explicitly.
- **LDS**: the footprint fits `get_lds_capacity_bytes()` on every arch it runs on.

### 3.8 Defaults, env vars, config
- aiter generally rejects permanent `AITER_*` env knobs: derive the behaviour from dtype,
  arch or shape. An env var is acceptable as a temporary rollback switch for a new
  default path (D2), documented, with when it goes (HK9).
- A tuned table row is keyed on everything the kernel was tuned for (arch, CU count,
  dtype, shape); a row added for one arch is not read on another (A2, A3).
- hipBLASLt solutions do not go into shared tuning configs (D3).
- A new dependency is in the requirements, or a ROCm-only import is guarded with a
  comment (HK11); a submodule pin is a commit on the upstream repository's branch (HK20).

### 3.9 Evidence the PR must carry
- Perf PRs: numbers with units, production shapes, reproduction info (command, ROCm
  version, GPU), base vs head (P1-P3, P6).
- Correctness: the op test for the changed path at this head, on the archs and dtypes it
  changes; for a change a downstream consumes, the downstream CI (`ci:atom`,
  `ci:atom_full`, `ci:sglang`, `ci:vllm`, `ci:vllm-di`, `ci:all`), which is skipped by
  default (E4).
- Check the experiment exercised the new path: a test on a shape the new branch never
  takes, a benchmark on the old kernel, a run on an arch the change does not reach.
- The description describes the diff. Doubt an implausible claim and ask for the source.
- A stable core-API change gets its owner's sign-off, not only CI and one approve (E5).

### 3.10 Tests that can fail
- A reference that is a structural twin of the kernel, a self-comparison, or a reference
  promoted to fp32 while the kernel runs in bf16/fp8 (HK10) cannot catch a regression.
- `atol` / `rtol` loosened with no stated reason.
- A test that logs its verdict instead of asserting it (HK19), or logs its failure
  detail below WARNING, which CI pins (HK18).
- A test placed where CI does not run it (K13): outside what REVIEW.md's test placement
  lists (`op_tests/test_*.py` and `tests/test_*.py` at the top level,
  `op_tests/triton_tests/**`, the files `.github/scripts/split_tests.sh` names), in
  `op_tests/multigpu_tests/` without the `ci:multi-gpu` label, or a file that runs no case
  the way CI runs it (an `op_tests/test_*.py` of `def test_` functions with no `__main__`,
  which the sweep executes with `python3`). A `main()` script with no `def test_` runs in
  the sweep, but pytest collects nothing from it (HK12b).
- A new op ships its unit test in aiter's op-test format (HK6).
- Throwaway scripts, local perf runs and `test_local_*.py` do not belong in the PR (HK1).

### 3.11 Cleanliness
- Dead code, debug prints (HK16), `print` instead of the aiter logger; an eager f-string
  in a logging call (HK13); `%d` on a value that can be None (HK14); `basicConfig` at
  import (HK17).
- `sys.path` mutation at module level (HK3); `develop=True` left on a new op (HK8); a TODO
  or stub in a new path (HK7).
- Comments: every number and factual claim matches the code or the PR's measurement; no
  narration-only comments.
- `ruff check` and `black --check` clean on every changed file (CI's check, not a review
  finding: REVIEW.md), with no new suppression (K12).
- Process: the title carries its area tag, one feature per PR, out-of-scope work taken
  out (HK2).
