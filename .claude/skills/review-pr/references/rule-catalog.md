# aiter PR rule catalog

The team checklist behind `review-pr`: where to look. Where it and SKILL.md or a rule
body (`rules_expanded.txt`) differ, they win. It decides nothing a review files -- the
class (a rule `rules.txt` derives; K11 for a defect no other names), the severity and the
basis are SKILL.md's (Steps 7 and 7.6a), a file's tier is triage's, and a code a rule
here has that `_rules_data.py` does not is no class. The maintainer's lens
(`maintainer-lens.md` section 3) takes precedence where the two differ. Rule codes (A1,
B3, ...) are internal labels — never put them in a finding's text.

Labels: **[blocker]** wrong output, crash, OOM, hang; **[should fix]** real but
bounded; **[note]** worth saying, not worth holding the PR for -- how bad such a defect
tends to be, never the severity a finding is posted at.

**Blocker gate — before calling anything a blocker, write down the concrete
input that triggers it**: the shape / scale / dtype / arch / value that makes it
fire (e.g. "at `token_id` > 16M with H=32, D=128 the int32 product exceeds
2^31"). No concrete trigger → it is "worth checking", not a blocker. This applies
to every rule below, including those that state no self-check of their own.

Contents
1. PR type → rules to check
2. Backbone file risk
3. Rules: A coverage · B silent bypass · C hardcoded arch/dtype · D uninitialized and
   boundary state · E cross-repo sync · F resource duplication · G multi-stream ·
   M multi-GPU tests · T Triton / Gluon
4. Performance evidence (P)
5. Housekeeping (HK)
6. Triage families → rule ids
7. AI-generated code: structural checks
8. Free-form questions and the blind-spot pass

---

## 1. PR type → rules to check

| The diff… | Check |
|---|---|
| claims performance | P1 numbers, P2 production shapes, P3 reproducible, P4 TP-split shapes, P5 setup cost, P6 base-vs-head timing |
| adds a new op or kernel variant | HK6 unit test, D7 fake function, E4 downstream CI, K13 test placement |
| changes an API signature (param added / removed / renamed, default or return type) | B6 propagation, E2 dead param, E5 core-API sign-off, K3 callers |
| adds a constexpr / dispatch value / routing flag | B4, C4 |
| changes dispatch (`aiter/ops/*.py`, `tuned_gemm.py`, `fused_moe.py`, `moev2/dispatch/`) | B1, B3, B4, A3, K9 |
| changes an arch / dtype gate | C1, C3, C4, C5 |
| changes a tuned config / CSV | A2, A3, D3, K10 |
| fixes a bug | A1 sibling variant, A4 regression test, root cause explained? |
| touches FP8 / quantization | C1, C2, C3 |
| changes kernel source (`csrc/`, `hsa/`, CK) | D1, D9, D11, D14, K11 |
| changes a Triton / Gluon kernel | T1, T2, T3, T4, T5, T6, T8, B2, B5 |
| changes a FlyDSL kernel | B8, D10, D10b, D12, D13 |
| transforms weights / adds a weight variant | F1 |
| adds async / multi-stream work | G1, G1b |
| adds `if/elif` that assigns a variable | D1b |
| adds `@compile_ops` / `torch.library.custom_op`, or changes an op's return dtype/arity | D7, D6 |
| changes launcher / buffer-offset / index arithmetic on long-context or large-batch paths | D9 |
| adds a C-extension kernel call or a raw-pointer launch | D8, D14 |
| removes or reverses a zero-init / assert / `.contiguous()` / documented invariant | D4 |
| adds a new default path | D2 rollback switch |
| changes a multi-GPU test | M1, M2 |
| changes a submodule pin or adds a dependency | HK20, HK11 |

## 2. Backbone file risk

A file is **Tier 1** when every op goes through it: `aiter/jit/core.py` (the JIT build
and module loader) and `aiter/__init__.py` (every `import aiter`). **Tier 2** holds the
dispatch or public API of an op shared across models and consumers, where a bug silently
corrupts all of them (`fused_moe.py` and its rewrite `moev2/`, `ops/mha.py`, `ops/attention.py`,
`ops/gemm_op_a8w8.py`, `mla.py`, `tuned_gemm.py`, `ops/moe_op.py`, `ops/quant.py`).
These are `_aiter_triage.py`'s `TIER1` / `TIER2`, the only tier lists. A header under
`csrc/include/` that ten or more translation units include (`rocm_ops.hpp`, the op
registry that changes by mechanical append, excepted) is on neither, but it is shared
code all the same: its includers are read as a Tier 2 file's callers are. An
`aiter/ops/*.py` wrapper is Tier 3: its blast radius is its own op.

When a Tier 1 file changes:
- List every changed function and grep its callers at the head, the whole tree (`git
  grep -n '<name>(' <headRefOid>`). A caller the PR does not mention is one to trace.
- `jit/core.py`: does every arch still build, is the cache key complete, does a prebuilt
  wheel still load?
- `__init__.py`: no `try/except` around the import block; can a new import truncate the
  namespace below it?
- State what breaks if the change is wrong (build failure / import error / silent wrong
  value) and what would detect it.

When a Tier 2 file changes: which consumers and models use it, is one path of each
tested, are production shapes covered (single-token decode, long prefill, the TP-split
head counts), and are the archs and dtypes it affects exercised?

Verbatim duplication of one algorithm across backbone files (same formula and
comments, names swapped) is D5.

---

## 3. Rules

### A — Coverage gaps: "fixed one path; the same bug lives in a sibling"
- **A1** [should fix; blocker on Tier 1/2] A fix to a kernel's address math, bounds,
  type widening or layout is not applied to its siblings (`_opt`, `_prefill`, `_decode`,
  `_v2`, `_fast`, another arch's copy).
- **A2** [should fix] A shared path changes with validation on one model, arch or shape
  family only.
- **A3** [should fix] The activation condition is broader than the scope that was
  validated.
- **A4** [should fix; blocker on a backbone kernel] A new feature branch in an existing
  kernel with no regression test for the old path.

### B — Silent bypass: "the code looks complete but some inputs take the wrong path"
- **B1** [blocker] A dispatch gate with a parameter it never checks.
- **B2** [blocker] A Triton `tl.load` / `tl.store` without a mask.
- **B3** [should fix] String dispatch without normalization (case, aliases).
- **B4** [should fix; blocker when it crashes] A new dispatch value not handled by every
  path, with no warning or assert.
- **B5** [should fix] A Triton `tl.constexpr` safety check disabled without an invariant
  proof.
- **B6** [blocker / should fix] API propagation incompleteness: a parameter added,
  removed or renamed does not reach every receiver, export or backend.
- **B7** [should fix] An over-conservative assert blocks valid shapes.
- **B8** [blocker] A FlyDSL buffer or descriptor bound not tied to the tensor's real
  extent.

### C — Hardcoded arch / dtype
- **C1** [should fix] An fp8 fnuz check by arch name instead of the tensor's dtype.
- **C2** [should fix] An fp8 scale bound hardcoded (448 is not gfx942's max).
- **C3** [should fix] A dtype hardcoded without checking the actual tensor.
- **C4** [should fix] A new GPU arch string literal in a dispatch condition.
- **C5** [should fix] The shared `chip_info` helpers are the ISA gate, not ad-hoc checks.

### D — Uninitialized and boundary state
- **D1** [blocker] An atomic reduction into an uninitialized buffer.
- **D1b** [blocker] A Python variable bound on only some branches (`UnboundLocalError`).
- **D2** [should fix] A new default path with no rollback switch.
- **D3** [blocker] hipBLASLt solutions in shared tuning configs.
- **D4** [blocker] An invariant reversed (zero-init, assert, `.contiguous()`) with no
  citation of why it is now safe.
- **D5** [should fix] Verbatim duplication across backbone files.
- **D6** [blocker] A fake / meta function whose dtype or shape does not match the op.
- **D7** [blocker] A new `@compile_ops` without a fake function.
- **D8** [should fix] A kernel wrapper missing its contiguity check.
- **D9** [blocker] int32 overflow in GPU pointer or offset arithmetic at production
  scale.
- **D10** [blocker] FlyDSL compile-and-launch treated as compile-only.
- **D10b** [should fix] A raw `arith.*` dialect op in new FlyDSL kernel code.
- **D11** [blocker] A struct field added or removed where the layout is pinned.
- **D12** [should fix; blocker once it forces a cache miss] A new FlyDSL runtime contract
  the AOT pre-compiler was not taught.
- **D13** [blocker] A cached FlyDSL handle keyed on less than it was compiled for.
- **D14** [should fix; blocker when a named input reads or writes out of bounds] A
  raw-pointer launch without the tensor's contract checked.

### E — Cross-repo sync
- **E1** [should fix] A new aiter symbol or kwarg a consumer needs, with no linked
  consumer PR.
- **E2** [note] A new parameter with a backward-compatible default that nothing passes.
- **E4** [blocker] Downstream CI (`ci:atom`, `ci:atom_full`, `ci:sglang`, `ci:vllm`, `ci:vllm-di`, `ci:all`) skipped on
  a change a downstream consumes.
- **E5** [blocker] A stable core-API change merged on CI and one approve, without its
  owner's sign-off.

### F — Resource duplication
- **F1** [should fix] A new weight variant kept alongside the original.

### G — Multi-stream
- **G1** [blocker] Missing HIP stream synchronization before a side stream's result is
  read.
- **G1b** [should fix] A blocking `queue.get()` without a timeout.

### M — Multi-GPU tests
- **M1** [blocker / should fix] A multi-GPU test's default run starts more than one
  process group.
- **M2** [blocker] No `--full` result in the PR description for a changed multi-GPU
  test.

### T — Triton / Gluon
- **T1** [blocker; should fix if the bound is provably a multiple of the block]
  `tl.load` / `tl.store` with no `mask`.
- **T2** [should fix] `mask=` with no `other=`.
- **T3** [should fix] `num_warps` / `num_stages` carried over without re-tuning.
- **T4** [should fix] AMD launch knobs hardcoded across archs.
- **T5** [blocker] Accumulator precision.
- **T6** [blocker] The grid and `program_id` disagree.
- **T8** [should fix] A launch knob hardcoded in kernel source instead of the config
  system.

---

## 4. Performance evidence (P)

- **P1** A perf claim with no numbers with units (screenshots are not numbers).
- **P2** Numbers only for toy shapes (M≤256, one token, one model).
- **P3** No reproduction info: command, ROCm version, GPU, TP config.
- **P4** A new attention / norm kernel tested only at the full head count, not the
  per-device count at TP=4/8.
- **P5** The timing window excludes a cost real callers pay on every call or cold start
  (a one-time, amortized setup is correctly excluded).
- **P6** A kernel changed and no base-vs-head timing on the same GPU exists.

## 5. Housekeeping (HK)

| Code | Check |
|---|---|
| HK1 | A temporary script committed (`.sh`, `runperf*.py`, `test_local_*.py`) |
| HK2 | Files with no connection to the PR's purpose |
| HK3 | `sys.path` mutation at module level |
| HK4 | `kpack: 1` in a gfx950 config |
| HK5 | The Nth variant of the same op family: consider a unified API |
| HK6 | A new op with no unit test in aiter's op-test format |
| HK7 | A TODO / stub / `raise NotImplementedError` in a new path |
| HK8 | `develop=True` left on a new `@compile_ops` |
| HK9 | A new permanent `AITER_*` env knob |
| HK10 | A test reference promoted to fp32 while the kernel runs in bf16 / fp8 |
| HK11 | A new third-party dependency |
| HK12 | A new test lands where CI never runs it |
| HK12b | A new `test_*.py` pytest collects nothing from |
| HK13–HK19 | Logging hygiene: eager f-strings, `%d` on None, debug-flag wrappers, `print()` in tests, `basicConfig` at import, failure detail below WARNING, a verdict logged instead of asserted |
| HK20 | A submodule pinned to a commit on no upstream branch |

## 6. Triage families → rule ids

`triage.py`'s FAMILIES table is the one source of which rules a diff derives;
`rules_expanded.txt` says, under each rule, which families derived it. The table below is
that table as `triage.condition` words each row.

| Family | When | Rules |
|---|---|---|
| text-only | every path prose | K1, K2 |
| tier1-backbone | area `tier1`, build/product/test | A2, D4, D5, E5 |
| tier2-shared-op | area `tier2`, build/product/test | A1, A2, B6, D5, E4 |
| dispatch-and-state | any path, product | A3, B1, B3, B4, B7 |
| ops-wrapper | area `ops-wrapper`, product | B6, D6, D7, D8, E1, E2, E4 |
| arch-dtype | any path, product | C1, C2, C3, C4, C5 |
| kernel-source | area `kernel`, product | A1, A4, D1, D9, D14, G1 |
| python-control | area `python`, product | D1b, D2 |
| tuning-configs | area `configs`, product | D3, HK4 |
| struct-abi | area `header`, product | D11 |
| flydsl-import | any path, product, head blob imports `flydsl` | B8, D10, D10b, D12, D13 |
| flydsl-tree | area `flydsl`, product | B8, D10, D10b, D12, D13 |
| triton-mask-bounds | any path, product, head blob imports `triton` | B2, B5, T1, T2, T5 |
| triton-launch-cfg | any path, product, head blob imports `triton` or passes a call `num_warps=` or passes a call `num_stages=` or passes a call `num_ctas=` or passes a call `waves_per_eu=` or passes a call `matrix_instr_nonkdim=` or passes a call `kpack=` | T3, T4 |
| triton-grid-map | any path, product, head blob imports `triton` or passes a call `num_warps=` or passes a call `num_stages=` or passes a call `num_ctas=` or passes a call `waves_per_eu=` or passes a call `matrix_instr_nonkdim=` or passes a call `kpack=` | T6 |
| triton-launch-knob-hardcoded | any path, product, head blob imports `triton` or passes a call `num_warps=` or passes a call `num_stages=` or passes a call `num_ctas=` or passes a call `waves_per_eu=` or passes a call `matrix_instr_nonkdim=` or passes a call `kpack=` | T8 |
| resource-duplication | any path, product | F1 |
| blocking-queue | any path, product | G1b |
| multigpu-tests | area `multigpu-tests`, build/product/test | M1, M2 |
| perf-evidence | any path, product | P1, P2, P3, P4, P5, P6 |
| test-hygiene | area `tests-tree`, test | HK10, HK12, HK12b, HK16, HK19 |
| python-hygiene | area `python`, build/product/test | HK3, HK13, HK14, HK15, HK17, HK18 |
| new-op | area `ops-wrapper`, product | HK5, HK6, HK8 |
| env-knob | any path, product | HK9 |
| submodule-pin | area `submodule`, build/product/prose/test | HK20 |
| new-dependency | any path, build/product | HK11 |
| new-file | any path, build/product/prose/test, added by the PR | HK1 |
| incomplete-code | any path, build/product/test | HK7 |
| scattered-diff | any path, build/product/prose/test, 3+ top-level directories | HK2 |
| generic-code | any path, build/product/test | A1, B1, D4 |
| review-md | any path, build/product/prose/test | K1, K2, K3, K4, K5, K6, K7, K8, K9, K10, K11, K12, K13 |

---

## 7. AI-generated code: structural checks

A clean description is cheap to produce; when the diff changes code, run these.

1. **Hallucinated symbols.** Grep every symbol new to the diff (function, kwarg,
   enum, attribute, import) against its real definition in aiter / torch / triton /
   flydsl. One you show absent from a module the clone holds is a defect; one of a
   repo the clone does not hold is evidence to ask for (SKILL.md Step 6).
2. **Twin divergence.** Compare mirrored code (fwd/bwd, v2/v3, prefill/decode,
   per-arch) field by field: one side int64 the other int32, one masked the
   other not.
3. **Claims and numbers.** Does the code enforce what the description or a
   comment says? Trace the most impressive number to its output or the author's
   report of a run; a number you cannot trace is `[unverified]`.
4. **Safety theater.** Is each new guard reachable (its call chain from a public op,
   every arch and dtype branch included), can it fire, does an `except: pass` swallow a
   real error?
5. **Tests that cannot fail.** Reference twin of the kernel, loosened tolerance,
   self-comparison, a reference at a different precision.
6. **Magic constants** with no derivation or tuning basis.

Warning signs: description says WHAT not WHY; perf numbers are clean integers or
screenshots only; tests only at M ≤ 256 or one token; template "Test Plan" left
blank; `sys.path` edits at module level; an AI-attribution footer. Three or more
signs, or any structural check firing, means read dispatch logic and coverage
closely.

---

## 8. Free-form questions and the blind-spot pass

- Does the algorithm fit the MI300X / MI355X memory hierarchy (LDS, VGPRs, HBM)?
- MLA / paged attention: does the paged vs dense KV distinction hold throughout?
- MoE: sorting, padding and expert masks correct for every top-k and EP shard? Is the
  denominator the right parallelism degree — EP shards experts, TP shards matrices?
- Quantization: scale order, scale layout and dtype promotion.
- Size arithmetic: missing factors (a page count not multiplied by the page size).
- `.copy_()` into a buffer where an `out=` exists.
- LDS: the footprint fits `get_lds_capacity_bytes()` on every arch the kernel runs on.

Last, before writing: **is there any correctness risk, resource hazard or edge
case in this diff that nothing above caught?** If yes, file it as SKILL.md Step 7.5
says.
