# Rule bodies

Not loaded with the skill. `triage.py expand` emits only the blocks the diff derives,
into $WORK/rules_expanded.txt. Rule ids and text are unchanged from when these lived in
SKILL.md; edit them here.

### A — Coverage Gaps
_"Fixed one path; the same bug lives in a sibling."_

**A1 — Sibling kernel not fixed** ⚠️ (🔴 if in Tier-1/2 backbone)
Fix changes address calc, bounds check, type widening, or data layout in a CUDA/HIP kernel:
scan the same file for variants named `_opt`, `_prefill`, `_decode`, `_prefill_opt`, `_v2`, `_fast`.
Real example (PR#3841): strided q_nope OOB fix applied to decode kernel; `_prefill_opt` in the same file had the same bug unfixed.
**Evidence:** `$WORK/siblings.txt` pairs the changed function with a variant of it in the
same file that still carries a line this PR changed -- `_moe_gemm_a8w4_decode` against
`_moe_gemm_a8w4_prefill`, `mla_decode_fwd` against `mla_v40_decode_fwd`,
`kernel_unified_attention_2d` against `_3d`. 18.0% of 600 open PRs. A variant may
legitimately diverge, so the pair is what is handed over, not a verdict.

**What was tried first and dropped, so it is not retried:** the same idea across whole
files -- a deleted line still present verbatim in a file this PR does not touch -- runs at
13.2%, or 10.0% once the line must carry an operation. Half of eight read were real; the
rest were boilerplate two files share for no reason (`for(int i = 0; i < 4; i++)`, a device
guard, `HEAD_DIMENSION_OPTIONS = [128]`), and narrowing cost a real hit for every two noise
hits it removed. Whole-file verbatim identity cannot separate a sibling that needs the same
fix from one that shares boilerplate. Scoping to variant FUNCTIONS in the changed file is
what made it work.
→ `⚠️ A1: same bug may exist in [variant] — check kernel family in this file`

**Evidence:** `$WORK/kernel_tests.txt` lists new kernel files for which this PR adds no
test pytest would collect (6.5% of 600 open PRs). A benchmark is not a test. HK6 is where
the judgement goes; that file is what saves establishing the absence by hand.

**A2 — Shared path, no cross-model validation** ⚠️
Changed code shared across model families (not model-specific): validated on all?
Real example (PR#3891): valarLip: "please make sure e2e CI passes before changes to common part."
→ `⚠️ A2: change touches shared path — e2e or cross-model validation needed`

**A3 — Activation condition broader than validated scope** ⚠️
New dispatch condition (e.g., `if is_deepseek():`) enables a kernel for more archs/models than tested.
Real example (vLLM#16435): FusedMoE activated for wrong model families → follow-up restrict PR needed.
→ `⚠️ A3: activation condition [X] enables more than validated scope [Y]`

**A4 — New feature branch in existing kernel without regression test** ⚠️/🔴
A PR adds a new dispatch branch (new activation type, new dtype, new quant path) to an existing kernel but does not test that existing operators' correctness and performance are preserved. Adding a branch often touches shared code: widening a template condition, narrowing a guard, refactoring a shared lambda, changing a scale computation. These side-effects can silently regress every pre-existing path.
Trigger: the diff adds a new `if/elif/else` branch or a new template specialization to an existing kernel, and the new branch shares code (constants, scale logic, store paths, bias conditions) with pre-existing branches.
What to check: (1) every shared constant or condition the PR changes — does the change preserve the old value for old inputs? (2) are existing paths tested in the PR's test plan, or only the new path? (3) for perf-sensitive kernels, is there a before/after benchmark on old paths?
Severity: 🔴 if a shared constant or condition provably changes behavior for existing inputs (wrong scale, skipped reciprocal, dropped bias). ⚠️ if the shared path change is theoretically safe but untested on old inputs.
FP self-check: a new branch that is fully gated by `if constexpr(NewFeature)` and touches no shared code is exempt — it cannot affect old paths. Only fire when the diff modifies code that old paths also execute.
Real examples: PR#5708 narrowed `enable_bias` from `_needs_swiglu_bias_support()` to `activation == Swiglu && _needs_swiglu_bias_support()` — could have regressed Situv2 bias on Opus/FlyDSL paths (analyzed as safe, but not tested). PR#5985 widened `kStoreTakesDivisor` to include `fp16_t` — broke the reciprocal scale on gfx942 fp16 MXFP8 quant (scale_err=55/56 groups), because the software convert path expected the reciprocal but received the raw divisor. PR#5914 added optional fp8 Q output to fused_qk_norm_rope kernel using a runtime pointer check (`if (q_out_fp8 != nullptr)`) instead of a template parameter — VGPR usage rose from 96 to 98 at head_size=512, crossing an allocation granule and dropping occupancy from 5 to 4 waves/SIMD for every existing caller passing nullptr; fixed by introducing a `HAS_Q_FP8` template parameter so the non-fp8 instantiation is byte-identical to the original.
→ `🔴/⚠️ A4: new [feature] branch added to [kernel] — shared [code/constant] changed, verify existing [paths] are not regressed`

---

### B — Silent Bypass
_"The code looks complete but certain inputs silently take the wrong path."_

**B1 — Dispatch gate with unchecked parameter** 🔴
New `if/elif/else` branch: for each parameter gated off — is it **asserted** (None/zero) or **forwarded**?
If neither: wrong results, no crash, no error.
Trigger: `dropout_p`, `window_size`, `block_table`, `logits_soft_cap`, `alibi_slopes`, `is_causal`.
Real example (PR#3576): `block_table is not None` False-branch computed dense attention silently.
Real example (PR#3390): `is_causal=True` not forwarded → "fake causal" fmha passed all CI.
→ `🔴 B1: [param] silently ignored in [branch] — assert or forward`

**B2 — Triton tl.load / tl.store without mask** 🔴
Unmasked load when dim is not a multiple of BLOCK_SIZE → silent garbage read, no segfault.
Common non-aligned dims: `seqlen`, `vocab_size`, `hidden_dim`, `num_heads`, `head_dim`, `kv_lora_rank`.
FP self-check (do this before firing): confirm the loaded dim is NOT guaranteed a multiple of BLOCK_SIZE — i.e. it is not padded/rounded up at allocation, not `tl.cdiv`-tiled with a masked tail elsewhere, and not already guarded by an enclosing mask or a caller-side pad. An unmasked load on a provably-aligned dim is safe; do not fire. Name the concrete non-aligned dim value that triggers the OOB.
→ `🔴 B2: tl.load at [line] missing mask= — silent OOB on non-aligned inputs`

**B3 — String dispatch without normalization** ⚠️
`quant_type == "per_token"` before normalizing: aliases `"fp8_per_token"`, `"per-token"`, `QuantType.per_Token` silently miss the branch.
Real example (PR#3981): raw string compare in `parallel_state.py` — alias callers missed torch-compile fast path.
→ `⚠️ B3: string dispatch [cond] without normalization — aliases fall through to slow path`

**B4 — New dispatch value not handled by all paths, no warning** ⚠️/🔴
When a PR introduces a new routing value to a multi-way dispatch — a new dtype string (`'fp4'`), a new arch string (`'gfx1201'`), a new layout flag (`SWIGLU_INTERLEAVED`), a new constexpr enum value — every reachable dispatch branch must either (a) handle it explicitly, (b) fall through to a documented safe default, or (c) assert/warn before the wrong branch is reached. If any reachable branch silently falls through to behavior that is wrong for the new value, flag it.
Severity: 🔴 if the wrong path produces incorrect output silently (wrong layout, wrong kernel, wrong scale). ⚠️ if the wrong path is a safe-but-suboptimal default (e.g., generic tile depths instead of tuned fp4 depths).
Exception: an upstream assert/raise/isinstance check that prevents the bad value from entering the branch → not B4. A runtime assert that fires for the dangerous combo → not B4.
FP self-check: Is the uncovered branch actually reachable with the new value? Is there a caller contract (documented or asserted) guaranteeing the bad combo never occurs?
Real examples: GGUU flag not wired into gfx950 Triton path — runtime assert guards the explicitly dangerous combo but the remaining gap is silent (aiter#4169); fp4 silently falls through to `in_dtype in ('fp8','int8')` tile table, uses generic preload depths (aiter#3941); cross-attention + mt=1 on gfx1250 falls through to get_heuristic_kernel with no gfx1250 kernel compiled for that combo (aiter#3939).
→ `🔴/⚠️ B4: [new value] reaches [branch] which assumes [old value] — [what wrong thing happens] — add assert or explicit handling`

**B5 — Triton `tl.constexpr` safety check disabled without invariant proof** ⚠️
A `tl.constexpr` bool that gates a validity check (e.g., `CHECK_NEG_ONE_SENTINEL`, `CHECK_BOUNDS`) can be set `False` by a caller to skip the check. If the invariant the check enforces is not independently guaranteed on that path, illegal memory access or silent wrong values result.
Trigger: new `tl.constexpr` bool in a Triton kernel that disables a bounds/sentinel/validity check; caller comment says "X path can disable this" without documenting what guarantees the invariant holds on that path.
Real example (ATOM#1498): `CHECK_NEG_ONE_SENTINEL=False` disables the -1 slot filter in the paged prefill kernel; illegal access if any -1 slot appears without the check.
→ `⚠️ B5: [constexpr] disables [check] — document which caller invariant guarantees no [invalid value] on that path`

**B6 — API propagation incompleteness** 🔴/⚠️
When an API surface changes in dimension X, all downstream receivers (Y) must be updated. Unhandled propagation silently falls through to wrong behavior (Z).

| Sub-type | X (what changed) | Y (downstream not updated) | Z (failure) | Sev |
|----------|-----------------|---------------------------|-------------|-----|
| param-discard | new param in signature | function body | value accepted but never used | ⚠️/🔴 |
| param-removed | param removed from signature | all call sites (cross-repo if public) | TypeError at call time | 🔴 |
| repr-key | new Gluon constexpr | kernel repr key list | stale JIT binary served | 🔴 |
| arch-discard | arch-specific kwarg | non-target-arch path | kwarg silently discarded | ⚠️ |
| dispatch-silent | multi-backend fallback | caller logging | backend switch with no diagnostic | ⚠️ |
| rename | public symbol renamed | all importers (cross-repo if public) | AttributeError at import/call time | 🔴 |

Severity (param-discard): 🔴 if param controls output correctness (`expert_mask`, `q_scale`, `kv_scale`); ⚠️ for performance knobs or optional features with working defaults.
**Public-API scope:** if the changed symbol is a public op (`from aiter import X`, or lives in `aiter/ops/*.py` / `aiter/__init__.py`), param-removed and rename break cross-repo consumers (ATOM / SGLang / vLLM), not just same-file call sites — the downstream to check is every repo that imports it. Also apply E1 (is a linked consumer PR mentioned?) and E5 (owner sign-off for a stable core-API contract).
Exception: method override where base class forces the signature but subclass legitimately ignores the param — flag as 📝 (structural discard, not a bug).
FP self-check (rename / param-removed): before firing, confirm the old symbol is NOT preserved by a compatibility shim added in the same PR — a new same-named `def` wrapper (keeps `from aiter import old_name` resolving), an alias, or a binding pin (`@compile_ops(..., fc_name='old_name')` keeps the C++ symbol even when the Python fn is renamed). A rename/removal behind such a shim is backward-compatible — do not fire. Real non-example (aiter#4227): `get_mla_metadata_v1` renamed to `_impl`, but a same-named wrapper + `fc_name='get_mla_metadata_v1'` preserved both the Python and C++ symbols → not B6.
Real examples (param-discard): `expert_mask` accepted but `# return None` commented out → TP expert-parallel callers silently routed wrong; `v_scale` strides never computed — `sc_off` indexes v_scale_ptr using k_scale strides, wrong scale on non-contiguous tensors (aiter#3959); `gate_up` discarded when `is_guinterleave=False` (aiter#4167).
→ `🔴/⚠️ B6-[sub-type]: [what changed] — [downstream not updated] — [failure]`

**B7 — Over-conservative assert blocks valid shapes** ⚠️
`assert M % tileM == 0` when the kernel pads internally and handles non-aligned M.
Real example (PR#3998): wrapper asserted alignment; asm kernel padded — valid small-M shapes rejected at the Python layer.
FP self-check: Does the kernel actually handle non-aligned inputs, or does the assert reflect a real hardware requirement?
→ `⚠️ B7: assert [constraint] may be unnecessary — verify kernel handles non-aligned inputs before removing`

**B8 — FlyDSL buffer or descriptor bound not tied to the tensor's real extent** 🔴
`create_buffer_resource(t, max_size=True)` (also `ptr_buffer_resource`, `make_buffer_tensor`) declares "this buffer is as large as its allocation". When `t`'s bound dimension is a runtime extent — M, token count, `num_valid`, a per-expert count — the hardware `num_records` field then permits reads past the live data: silent garbage, no fault. Same defect in `make_tensor_descriptor_2d` when `oob_outer_bound` is set and `oob_inner_bound` is not, and in a 32-bit `voffset` that overflows on a >4GB weight.
**Evidence:** `$WORK/flydsl_bounds.txt` lists every such site on a line this diff adds, naming the bound argument. It is a candidate list, not a verdict.
FP self-check (do this before firing): confirm the bound dimension is NOT a compile-time constant, NOT an exact multiple, and NOT padded by the caller. Weights and caches — `sin_cache`, `cos_cache`, `rms_weight`, `block_table`, `plan` — are full-size and `max_size=True` is correct for them; do not fire. Of 76 such sites in the tree, the suspicious ones are those bound to M / token / expert counts. Name the concrete runtime value at which the read leaves the allocation.
Real example (aiter#4151 → fixed in #4546): `preshuffle_gemm.py` bound `arg_scale_a` with `max_size=True` while `scale_a` is per-row(M) and M is ragged. The same commit's comment — "B and scales are exact-multiple in N and stay max_size" — was false for `scale_a`; the code was written to match a premise that did not hold. `arg_scale_b` and `arg_bias` in the same function are per-N exact-multiple and were correctly left alone by the fix.
Second example (aiter#4849 → fixed in `e6592c373`): `make_tensor_descriptor_2d` bounded the outer extent of a scale tensor and not the inner one.
**Not D9.** D9 is `index * stride` overflowing int32 in Python, and its scanner already reads FlyDSL — it knows the `fx.Int64` spelling. B8 is the descriptor's `num_records` and the hardware voffset: nothing overflows in Python, the read leaves the allocation on the GPU. Two mechanisms, two rules; do not merge them.
**Not B2.** B2 is `tl.load` without a mask. There is no `tl` in FlyDSL, so B2 cannot fire on this backend at all — which is why a FlyDSL PR deriving `memory-safety` (B2 D1 G1) used to get nothing that could reach this class.
→ `🔴 B8: [call] binds [tensor] with max_size=True but [dim] is runtime-ragged — reads past the allocation at [value]`

---

### C — Hardcoded Arch / Dtype Assumptions
_"The constant is correct for gfx942/fnuz; it silently breaks on gfx950 or OCP e4m3."_

**C1 — FP8 fnuz check uses arch name** ⚠️
`if "gfx942" in arch: treat_as_fnuz()` — wrong. Same arch can have both fn and fnuz in flight.
Check IS fnuz: `tensor.dtype == fp8_fnuz`. Gate CONVERSION by arch is OK; inspection must use dtype.
Real example (PR#4073): valarLip: "check _is_fnuz by tensor's DType instead of arch."
→ `⚠️ C1: fnuz check uses arch name — use tensor.dtype comparison`

**C2 — FP8 scale bound hardcoded** ⚠️
`fp8_max = 240.0` → correct for fnuz (e4m3fnuz max=240), wrong for OCP e4m3 (max=448).
Use `get_dtype_max(dtype)` to derive; add a runtime guard if gfx942-only.
FP self-check: if the constant sits on a path already runtime-guarded to a single dtype/arch (e.g. inside an `if arch == 'gfx942':` block), the hardcode is safe there — do not fire; fire only when the path handles multiple fp8 flavors.
Real example (PR#4015): yzhou103: "would break for OCP e4m3 (max=448)."
→ `⚠️ C2: fp8_max hardcoded to [value] — use get_dtype_max(dtype)`

**C3 — Dtype hardcoded without checking actual tensor** ⚠️
Fixed `bf16`, `fp8_e8m0`, or similar in a forward path that handles multiple configs.
FP self-check first: search the unchanged lines of this file for the same hardcoded dtype — if it already appears pre-existing on the same path, this is not a new violation (do not fire as new). Fire only when the hardcode is newly introduced, or the path newly handles more than one dtype/config.
Real examples: ATOM#1423 "not always bf16"; ATOM#1458 "hard code to fp8_e8m0?"
→ `⚠️ C3: dtype hardcoded to [type] — should derive from actual tensor/config`

**C4 — New GPU arch string literal in dispatch condition** ⚠️
**FP self-check first (do this before deciding to fire):** Search the unchanged lines of this file for the same arch string (e.g., `'gfx1250'`). If that string already appears on an unchanged line → **do not fire** (pre-existing style, not a new violation). Only proceed if the arch string is genuinely new to this file.
Trigger (only after self-check passes): a new `+` line introduces an arch string literal in a dispatch condition (`if arch == 'gfx1250':`, `if 'gfx950' in arch_name:`), rather than routing through the central kernel registry or a named constant.
Also exempt: arch strings used only in comments, docstrings, or directory path strings; arch strings imported from a central registry module; arch strings used as **capability guards inside a kernel-specific wrapper function** (not in the centralized dispatch layer) — e.g., `get_gfx() == 'gfx1250'` inside `flydsl_flash_attn_batch_func` determines whether the FlyDSL variant is available; that check belongs in the wrapper, not in the central registry, and does not trigger C4 (aiter#3870).
Real examples: `'gfx1250'` new to `fused_mxfp4_quant.py` dispatch logic where no prior arch literals existed (aiter#3937 → fire C4); `'gfx1201'` added to `unified_attention.py` where `'gfx1250'` was already on line 79 (aiter#3956 → skip, pre-existing style); `get_gfx() == "gfx1250"` inside FlyDSL wrapper `flydsl_flash_attn_batch_func` (aiter#3870 → skip, capability guard not centralized dispatch).
C4 judges only the arch literal. Which helper a runtime wrapper calls is C5's question: a newly added runtime `get_gfx()` like the aiter#3870 guard fires C5, even though it skips C4.
→ `⚠️ C4: new arch string '[gfxNNNN]' hardcoded in dispatch — route through arch registry or named constant`

**C5 — Shared chip_info helpers are the ISA gate** ⚠️
Policy: `.github/instructions/aiter-ops-flydsl.instructions.md`. Do not invent a mixed-device, process-global, or first-`rocminfo`-agent finding against `get_gfx_runtime()` / `get_gfx()`.
The context picks the helper. Code that asks which GPU it is running on uses `get_gfx_runtime()`, which detects the live GPU: runtime dispatch (wrappers, launchers, kernel or tuned-config selection), test gates in `main()`, and the card a test records. Build-time codegen (`gen_instances`, AOT, module-level `csrc` selection) uses `get_gfx()`, which follows `GPU_ARCHS` and returns its last entry when that lists several targets, so on a multi-target build it can name an ISA other than the one installed (`GPU_ARCHS='gfx950;gfx942'` gives `gfx942` on an MI355X).
**FP self-check first:** only `+` lines count. `get_gfx()` or `gcnArchName` on unchanged lines is pre-existing style, not a new violation.
FIRE when a `+` line adds (a) a local ISA probe instead of the helpers (`gcnArchName`, `get_device_properties` read for architecture, a `rocminfo` parse), or (b) `get_gfx()` in a runtime dispatch path or a test gate. One such line fires even when other added lines use the right helper.
CLEAR only when every added architecture check uses the helper that fits its context.
Real examples (synthetic): `torch.cuda.get_device_properties(0).gcnArchName` added to `aiter/ops/mha.py` → fire (a); `get_gfx() == "gfx950"` added to kernel selection in an `aiter/ops/flydsl/` launcher → fire (b); `get_gfx()` added to the gate in `main()` of `op_tests/test_flydsl_<op>.py` → fire (b); `get_gfx()` on an unchanged test line → clear; `get_gfx()` added to an AOT target list → clear; `get_gfx_runtime()` added to a wrapper plus a new `gcnArchName` read in another file of the same PR → fire (a).
→ `⚠️ C5: new local ISA probe or get_gfx() in dispatch or a test gate — use get_gfx_runtime() for anything that asks which GPU is running, get_gfx() for build-time codegen`

---

### D — Uninitialized / Boundary State
_"The code writes or reads memory that was never properly initialized."_

**D1 — Atomic reduction on uninitialized buffer** 🔴
`atomic_fmax(*ptr, val)` = `*ptr = max(*ptr, val)`. If `*ptr` is uninitialized (from `::empty()`),
garbage dominates the max → corrupted amax → corrupted FP8 descale → silent wrong quantization.
Trigger: `atomic_fmax` / `atomic_max` + `::empty()` or non-zeroed allocation near it.
Severity: 🔴 for atomic accumulation (atomic_fmax, atomicAdd) — garbage propagates into every output element. ⚠️ for partial-sum buffers where a zero-weight coefficient mathematically cancels the contribution (e.g., online softmax with empty batch: `exp(-inf) × garbage = 0`); still flag because `0.0 × NaN = NaN` on IEEE hardware if the allocator returns dirty pages.
Real example (PR#4015): yzhou103: "AiterTensor::empty does not zero-initialize... garbage in v_amax silently corrupts descale."
→ `🔴 D1: [buffer] passed to atomic_fmax not zero-initialized — use ::zero() not ::empty()`

**D1b — Python-side UnboundLocalError from conditional assignment** 🔴
A variable is assigned inside an `if/elif` branch but referenced unconditionally after the block. Python does not detect this statically — `UnboundLocalError` or `NameError` fires only at runtime when the skipped branch is exercised. Silent in test environments that never hit the uninitialized path.
Trigger: new `if/elif` gate assigns a variable (`result = ...`) on some branches; a later line references it without a pre-block default. Check: is there a `var = None` or `var = default_val` before the if-block?
Exception: if there is a definitive `else` branch that also assigns the variable, or if the variable is only ever used inside the branch that assigns it.
Real example (ATOM#860): `needs_independent_noise` returned from `prepare_model()` tuple but assigned only in one branch of `prefill_forward` — other branch paths raised `NameError` when the sampler tried to use it.
→ `🔴 D1b: [var] assigned only inside [branch] but referenced unconditionally — add [var = default] before the if-block`

**D2 — New default path without rollback env-var** ⚠️
New implementation replaces existing default before wide validation: is there an env var to revert?
Scope: D2 is about a **temporary rollback kill-switch** for a risky default swap (meant to be removed once validated) — NOT a permanent feature-flag knob. aiter maintainers generally reject new *permanent* env vars (see HK9): a MoE activation knob added in #3593 was reverted in #4225. If the safe path can be auto-derived from dtype/arch/shape instead of an env var, prefer that; reserve the env var for a genuine short-lived rollback.
Real example (PR#3266): flydsl sort replaced opus sort; reviewer: "gate flydsl behind env var until validated on broader workloads."
→ `⚠️ D2: new default path needs rollback env-var for safe rollout`

**D3 — hipBLASLt in shared tuning configs** 🔴
Flag entries added or retuned to select hipBLASLt in shared tuning files. Saved solution indices vary
across builds; a recorded kernel name does not make them portable (PR#8166).
→ `🔴 D3: hipBLASLt config must not be committed`

**D4 — Invariant reversal without citation** 🔴
A documented safety invariant is reversed: old comment says "must X because Y" → new code removes X claiming "X not needed" but no spec/asm/test is cited to prove Y no longer holds.
Trigger: `::zeros() → ::empty()` / `torch.zeros → torch.empty` where old comment mentions "must" / "required" / "read back as zero"; assert deletion without explanation; `.contiguous()` removal; zero-init removal with contradicting justification.
Real example (aiter#4043): old: "trailing pad must read back as zero for the asm reader, so zero-initialise it here" → new: "trailing pad is never read by the asm reader, so no zero-init is needed" — two comments directly contradict; PR cites no spec. Human reviewers missed this, only saw the profiling screenshot.
→ `🔴 D4: [operation] reverses a documented safety invariant — cite the spec/asm/test proving new assumption is safe`

**Evidence:** `$WORK/guards.txt` sorts every deleted guard into moved unchanged, returned
in changed form, or gone, and prints the before/after pair for the changed ones. Start
there: 14.5% of the PRs that trip this family put every guard straight back, and the
changed pairs are where the reversal shows — `AITER_CHECK(p != nullptr)` becoming
`AITER_CHECK(p->size(0) >= n)`, `hidden_size >= (tile_k * split_k) * 2` becoming
`hidden_size >= (tile_k * split_k)`.

**D5 — Verbatim duplication across backbone files** ⚠️
The same fix is copy-pasted into 2+ Tier 1/2 backbone files with trivial name substitution (different variable names, identical algorithm and comments). AI code signature: changes look symmetric but each file's invariants may differ and were not independently verified.
Trigger: nearly identical `+` blocks appearing in two backbone files in the same PR diff; same formula / same comment structure / same magic constants, only variable names differ.
Real example (ATOM#1493): chunked indexer loop copy-pasted verbatim between `deepseek_v2.py` and `deepseek_v4.py` — same `(budget_rows // 128) * 128` formula, same `bit_length() - 1` fallback, same comment block, only variable names changed.
→ `⚠️ D5: identical algorithm in [file_a] and [file_b] — was correctness verified independently in each context, or copy-pasted?`

**D6 — Fake / meta function dtype or shape mismatch** 🔴
When a `gen_fake` / `_fake` / `abstract_impl` function is added or modified, its return tensor dtypes and shapes must match the real op exactly. torch.compile uses the fake to infer output types; a wrong dtype compiles cleanly but causes a dtype assertion or silent wrong values at runtime.
Trigger (1): diff contains a `_fake` / `gen_fake` function alongside the real op; compare each return tensor's dtype and shape against the real op's actual output.
Trigger (2): real op's return dtype or arity changes in the diff but no corresponding `_fake` / `gen_fake` change appears — the existing fake is now stale and will produce wrong types.
Real example (aiter#4110): `fused_allreduce_rmsnorm_quant_fake` returned `torch.empty_like(res_inp)` (bf16) as first element, but real op returns fp8 — wrong dtype for torch.compile's dtype checks. Human reviewers missed this entirely.
→ `🔴 [fake_fn] return [N] dtype is [X] but real op returns [Y] — torch.compile will assert or silently miscompute`

**D7 — New compile_op without fake function** 🔴
A new `@compile_ops` / `torch.library.custom_op` is added but has no corresponding `_fake` / `gen_fake` / `abstract_impl`. torch.compile traces the graph using fake tensors; without a fake, the op is a black box → runtime crash or silent fallback to eager inside a compiled region.
Trigger: diff adds a new function decorated with `@compile_ops` or `torch.library.custom_op`; grep for a `_fake` or `gen_fake` function with the same op name — if absent, flag.
→ `🔴 D7: [op_name] has no fake/abstract implementation — torch.compile will crash or silently fall back to eager`

**D8 — Kernel wrapper missing contiguous check** ⚠️
Python wrapper passes tensor to C++ / HIP kernel but doesn't assert `.is_contiguous()` or call `.contiguous()`. If the caller passes a strided tensor (slice, `.T`, output of non-contiguous `view()`), the kernel reads from wrong addresses — completely silent wrong result.
Trigger: new Python wrapper that calls a `@compile_ops` or C-extension kernel; check that non-trivially-shaped inputs (anything other than a freshly allocated `torch.empty`) are either asserted contiguous or explicitly made contiguous before the call.
→ `⚠️ D8: [tensor] passed to [kernel] without contiguous check — add .contiguous() or assert .is_contiguous()`

**D9 — INT32 overflow in GPU pointer arithmetic** 🔴 *(scanner-backed — read the scan output, not this prose)*

`scan_index_width.py` decides this family structurally and its candidate list is the input to
the finding; `triage.py` therefore does not put D9 on the read list. The text below
documents what the scanner looks for and what still needs a human — naming the production
scale at which the product exceeds 2^31. A rule that has a scanner should be consumed through
the scanner: re-reading the prose adds nothing and costs attention that the families without
one need.

C++ kernel launcher or Python wrapper computes a buffer offset, record count, or index in `int32` (or Python `torch.int32`) when the product of dimensions can exceed 2^31 (~2 billion) at production scale.
Common patterns: `token_id * (num_heads * head_dim)` overflows at token_id > 16M with H=32, D=128; `seq_start * K` overflows for long-context at seq_start > 256K with K=8192; gfx1250 TDM block descriptor count fields computed as Python int default to int64 — a missing `.to(torch.int32)` cast silently produces wrong offsets.
Trigger (structural, NOT a name list): a multiplication that feeds pointer or index arithmetic, where at least one operand derives from a **non-`constexpr` parameter of the enclosing kernel** — a value supplied at runtime, which is the only kind that can grow past 2^31 — and no operand is widened to 64 bits, counting a widening applied on an earlier line and carried in through a local name. `constexpr` tile constants bound the product at compile time and are excluded. Also fires on a TDM descriptor field feeding block offset computation without an explicit int32 cast.
**Why the trigger is structural, and why saying so was not enough:** an earlier version of this rule listed the names `token_id`, `seq_start`, `batch_offset`, `total_tokens`. Three real defects used none of them — `stride_out_batch`, `block_id`, `physical_block`, `context_kv_idx` — and the rule stayed silent on all three (aiter#1674 ×2, aiter#3541). The rule text was then rewritten to say "structural" while still defining index-shaped and stride-shaped by name, and the scanner behind it matched two name lists against operand text. Measured on aiter#4978, the PR that introduced the `moe_wgrad` overflow later fixed by #5132: **0 of the real defect lines were reported**, the one `moe_wgrad` candidate emitted was an already-`int64` line, and 390 candidates were produced overall. The scanner is now an AST pass with no name lists at all; on the same diff it reports 4 of 4, and on #5132 it reports none. Do not narrow it back to a name list.
**Production scale.** Step 1 printed `validate-kernel-pr/production_scale.md` directly beneath the candidate list: pool sizes, batch limits and stride semantics that the diff does not contain. Use those numbers to name the triggering case the 🔴 gate requires; if none of them puts the product past 2^31, clear the candidate and say so.

**The candidate list is already in context.** Step 1 ran `scan_index_width.py` over the diff and printed, per file, every distinct index×stride expression reaching pointer arithmetic with no 64-bit widening. Work that list: clear each candidate, and fire D9 only where you can name the production scale at which the product exceeds 2^31. If the list is empty, say so rather than skipping the category silently. **If the scan printed a `NOT SCANNED` section, D9 cannot be cleared** — those files were never examined, and an empty candidate list that excluded them is not evidence of absence. Report the unscanned files instead of reporting no candidates.
Real examples: `out_base = token_id * num_heads * head_dim` in int32 overflows at scale (PR#3844); forward kernel uses `Int32(seq_start) * Int32(K)` while the backward kernel correctly uses int64 (PR#4113).
→ `🔴 D9: [index expr] in int32 — widen [index operand] to int64 before multiplying by [stride], overflows at [concrete production scale]`

**D10 — FlyDSL compile-and-launch treated as compile-only** 🔴
`flyc.compile(exe, *args)` with live device arguments compiles **and launches once**, then returns the `CompiledFunction`. It launches nothing under `COMPILE_ONLY=1` (it returns `None`) or when any argument is a CPU tensor or a placeholder. Verified on FlyDSL 0.4.0 and 0.4.1 (MI355X, 2026-10-30), and asserted by FlyDSL's own `tests/unit/test_aot_export.py::test_cached_compile_launches_without_export_work`.
FIRE when a `+` line (a) calls the returned handle right after `flyc.compile(exe, *args)` on the same path with the same live arguments: two launches, which corrupts any kernel that accumulates, uses atomics or updates in place; (b) compiles with CPU or placeholder arguments, or under `COMPILE_ONLY`, on a runtime path and returns without launching: the outputs stay unwritten; or (c) calls `flyc.compile` with live buffers on a preload or warm-up path that must not dispatch: use `tensor_shim._preload_compiled`.
CLEAR: `tensor_shim._run_compiled` / `_compile_and_run` on a cache miss compiles (which launches) and caches the handle for the next call. That is correct; do not ask for `cf(*args)` there.
History: an earlier version of this rule asserted that `flyc.compile` does not execute and asked for `cf(*args)` on the miss branch, which would launch twice. FlyDSL dev builds between FlyDSL#1202 and FlyDSL#1278 did skip the launch when an optional pointer was null (the 20 NaN failures on aiter#6424); released 0.4.0 and 0.4.1 launch.
→ `🔴 D10: [fn] [launches twice | never launches] on [path] — flyc.compile with live device args already launches once`

**D10b — Raw `arith.*` dialect op in new FlyDSL kernel code** ⚠️
Only the names in `fx.arith.__all__` (`cmpi`, `cmpf`, the `max`/`min` variants, `ceildiv`, `shrui`, `fastmath` and its enums) are stable FlyDSL API. Raw ops such as `arith.bitcast` are the upstream MLIR dialect, and FlyDSL's `api-stability` skill reports every direct use. A raw `arith` op given an fx numeric value also fails at trace time (`Operand 0 of operation "arith.bitcast" must be a Value`).
FIRE when a `+` line in a FlyDSL kernel calls a raw `arith.*` op that is not in `fx.arith.__all__`. Ask for the typed fx form, such as `fx.Float32(v).bitcast(fx.Int32)`, a Python operator, or `fx.arith.cmpi`. Where no typed form exists, the call needs a comment naming the missing API.
FP self-check: only `+` lines count; existing raw calls (for example in `kernels/moe/mega_moe/gfx1250/dispatch_tdm.py`) are pre-existing. Do not ask for `arith.unwrap()`: it keeps the raw op.
Verified (FlyDSL 0.4.0 and 0.4.1, MI355X): the typed `.bitcast` and `arith.bitcast(arith.unwrap(v))` lower to the same `llvm.bitcast` and are bit-exact.
→ `⚠️ D10b: raw arith.[op] at [file:line] — use the typed fx form ([suggestion]) or comment which API is missing`

**D11 — Struct field added or removed with a pinned ABI** 🔴

_"The layout is a contract with something that was compiled separately."_

Trigger: `$WORK/struct_abi.txt` names it — a `struct`/`class` whose fields this diff moves
and which the tree pins with `offsetof(` / `static_assert(sizeof(...))`. Derived from the diff
alone this fired on any field churn at all (aiter#5223: six headers, no assertion near them);
whether a layout is pinned is a fact about the tree. aiter pins every kargs struct a
hand-written code object reads — `csrc/py_itfs_cu/` carries 40 such assertions across 37
files, and 6% of open PRs touch one.

Inserting a field anywhere but the end shifts every offset after it. The assertions exist to
turn that into a compile error rather than a wrong-address launch; the failure to look for is
a PR that changes the layout and leaves them alone.

Real example (aiter#5220): two `int`s added between `stride_qo_h` and `stride_kv_page` of
`pa_sparse_prefill_kargs`. `sizeof` goes 112 → 120 and the offsets of `stride_kv_page` and
`softmax_scale` each shift by 8, so all three assertions in the *same translation unit the PR
edits* fail. The assertion text says what is actually required: rebuild the gfx1250 code
objects, then update the table.

FP self-check: appending at the end of the struct shifts nothing, and a PR that updates the
assertions alongside the field is the correct shape — do not fire on either.
→ `🔴 D11: [field] added to [struct] before [next field] — sizeof and the offsets after it shift; update the PA_GFX1250_CO_ABI table and rebuild the code objects, or append at the end`


**D12 — New FlyDSL runtime contract the AOT pre-compiler was not taught** ⚠️ (🔴 once it forces a cache miss)
`aiter/aot/flydsl/` pre-compiles kernel variants by re-deriving the runtime's own conditions, so it holds a second copy of them — and the copy drifts. When a PR adds a public definition to a module AOT imports from and never wires it in, AOT keeps enumerating the variants it knew about: the cache covers shapes the runtime no longer asks for, and the runtime asks for shapes nothing compiled. The symptom is a miss, a fallback, or the wrong tile — not a crash.
**Evidence:** `$WORK/aot_pairing.txt`. Pairing is by symbol, taken from AOT's own import statements (24 modules, 62 symbols on the tree this was written against). A candidate is a public top-level definition the diff ADDS, in a module AOT imports from, that AOT does not already import and whose name appears nowhere in the diff's AOT hunks.
FP self-check (do this before firing): a helper the pre-compiler has no reason to call is fine. Ask whether the new symbol decides WHICH variant gets built — a tile resolver, an activation or bias condition, a dtype parse. If it does not participate in AOT's variant enumeration, do not fire.
Real example (aiter#4397 → fixed in #4429): `313502261` added `resolve_flydsl_stage1_tile_n` and `resolve_flydsl_stage2_tile_k` together, wired only stage2 into AOT, and left stage1 unmentioned in its AOT hunks. AOT pre-compiled a `tile_n` the runtime never requests; `a177781d4` imported it 32 commits later. Note that #4397 *does* touch AOT — the defect is a path missed, not a side untouched, which is why "ops changed, AOT untouched" would catch nothing.
Second example (`e4c980fec`): AOT's `parse_csv` derived `enable_bias` from a hand-copied runtime condition. The comment that fix deleted names the mechanism: "Match the RT condition in fused_moe.py / test_moe_2stage.py".
**Not A1.** A1 pairs a changed function with a variant of itself by shared name stem. `parse_csv` and `resolve_flydsl_stage1_tile_n` share nothing; these are two layers that must agree, not two copies of one bug.
→ `⚠️ D12: [symbol] added to [module] which aiter/aot/flydsl/[file] imports from, and no AOT hunk mentions it — AOT will enumerate variants the runtime no longer requests`

**D13 — Cached FlyDSL handle keyed on less than it was compiled for** 🔴
A `CompiledFunction` skips argument checks. Between calls only data pointers, scalars and the stream may change, and its fast path does not fill in defaulted arguments. A cache that stores handles — `tensor_shim._run_compiled` (`exe._cf`, `specialization_key`), `FastJitLauncher`, a module-level dict — must therefore key everything else that changes the compiled kernel or where it runs: the device, each tensor argument's dtype, rank and unit-stride axis (as `kernels/topk/topk_launch.py:_launch_key` does), constexpr choices, and mode globals the builder reads.
FIRE when a `+` line adds or changes such a cache, or routes a call through one, and an input that changes codegen or the device can vary between calls without reaching the key. Name the input and two calls that would share one handle.
FP self-check: strides other than the unit-stride axis are runtime values in FlyDSL's layout-dynamic memrefs, so a padded-row view through a handle compiled for a dense tensor is correct (verified). Pointer-only launchers that pass strides as scalars carry no layout in the key; still check the device. One-process-per-GPU serving never switches device; tests, tuners and single-process multi-GPU use do.
Verified (FlyDSL 0.4.0 and 0.4.1, MI355X, 2026-10-30): a handle cached for a contiguous 1-D tensor and reused on a stride-2 view wrote outside the view, and a fresh compile rejects that view; a handle cached on device 0 and reused on device 1 failed with `hipErrorInvalidDevice`, which FlyDSL prints but does not raise, so the next torch call failed instead.
Real examples: aiter#5686 (stride pattern keyed out by `exe._cf`, 63 of 64 rows wrong), aiter#6670 (cross-device `_cf`), aiter#5795 (BF16 rounding-mode global missing from the key).
→ `🔴 D13: [cache] keys [what it keys] but [input] changes the compiled kernel — [call A] and [call B] share one handle`

**D14 — Raw-pointer launch without the tensor's contract checked** ⚠️ (🔴 when a named input reads or writes out of bounds)
A launcher that passes `data_ptr()` / `ptr_arg(t)`, or builds a buffer resource, gives the kernel an address and nothing else. For each tensor added to such a launch on a `+` line, check: it is on the launch device (a CPU tensor becomes an invalid GPU pointer) and the launch runs under `torch.cuda.device(x.device)`; it has the `stride(-1)` / `stride(0)` the kernel assumes (`expand` gives stride 0; transposed views); it meets the alignment of the kernel's vector loads; its length covers the grid; and i32 offset products are widened before they can reach 2^31 bytes (bytes, not elements).
FP self-check: name the concrete input that breaks. Do not ask a cudagraph-safe or metadata-only wrapper to read device tensor contents on the host, and before proposing a tighter bound name a legal call it still accepts: an empty shard, a zero-length row, the caller's real layout.
Real examples: aiter#5686 (`expand` with `stride0=0` aborts the process), aiter#6670 (CPU K/V forwarded as GPU pointers; launch on the wrong device), aiter#6496 (CPU tensors reaching raw pointers), aiter#5626 (strided Q and cache, odd-stride misalignment), aiter#4188 (Int32 offset wrap whose first fix bounded a dword index instead of bytes). Over-tight checks that rejected legal calls: aiter#6026 (the real transposed `conv_state`), aiter#6702 (empty sequences).
→ `⚠️ D14: [tensor] reaches [kernel] as a raw pointer without [check] — [input] [reads/writes] [where]`

---

### E — Cross-Repo Sync
_"The change is incomplete without a matching update in another repo."_

**E1 — New aiter symbol or kwarg without linked aiter PR** ⚠️
New `from aiter import X`, new kwargs on aiter calls, new aiter usage: PR description links an aiter PR?
New kwargs may require an aiter version not yet released.
Real example (ATOM#1494): `emit_bf16=True` kwarg added → needed aiter PR first.
→ `⚠️ E1: new aiter usage — corresponding aiter PR not mentioned`

**E2 — New param with backward-compatible default is dead code** 📝
New param added with default that preserves old behavior: the fix only activates when a consumer passes non-default. Who updates the consumer?
Real example (PR#3773): `max_seqlen=-1` added in aiter; fix never activated until ATOM passed actual value.
→ `📝 E2: new API param needs consumer-side update to activate — follow-up tracked?`

**E3 — Plugin bridge not updated** ⚠️
PR changes KV layout, function signature, or data structure that `deepseek_v4_bridge.py` / `sglang_bridge.py` read directly.
Real example (ATOM#1423): paged-SWA layout changed; bridge still used old layout.
→ `⚠️ E3: [structure] changed — plugin bridge sync needed`

**E4 — Downstream CI skipped on a change downstream consumes** 🔴
aiter's downstream tests (ATOM, SGLang, vLLM) are SKIPPED BY DEFAULT and only run when a label is added — `ci:atom` (DeepSeek-R1-0528, GPT-OSS-120B), `ci:sglang` (DeepSeek-R1-MXFP4, Qwen 3.5), `ci:vllm` (GPT-OSS-120B, DeepSeek-R1-0528, Kimi-K2.5), `ci:all` (all of the above), or `ci:atom_full` (ATOM accuracy suite; only for FlyDSL/Triton upgrades). A PR that changes an op a downstream consumes can pass every *aiter* check with the downstream job skipped, merge green, and break the downstream silently — visible only after merge.
**Staleness guard:** the label→model mapping here is a snapshot. Before quoting a specific model for a label, confirm the current `ci:*` definitions in `.github/workflows/*.yaml` — the model roster rotates, and a stale mapping produces a confidently-wrong label recommendation.
Which label (be precise, do not reflexively pick `ci:all`):
1. **Dispatch reachability** — is the changed/new kernel wired into a default dispatch path? A pure-additive, arch-gated kernel not in any default path is unreachable by downstream → exempt, no label needed.
2. **Map activation → model** — if reachable, read the branch's activation condition (arch × dtype × shape × model gate) and map it to a model (e.g. 128-head fp8 MLA decode on gfx950 → DeepSeek-V4).
3. **Minimal label set** — DeepSeek is exercised by atom+sglang+vllm (≈ `ci:all`); Qwen 3.5 → `ci:sglang` only; Kimi-K2.5 → `ci:vllm` only; GPT-OSS-120B → `ci:atom`+`ci:vllm`.
Fallback: if you cannot trace the activation to a specific model but the diff changes the behavior of an mla/fused_moe/attention/quant/gemm/jit-core path, default to `ci:all` — a wasted CI run is far cheaper than a broken downstream.
Check: in the PR's statusCheckRollup, if `Atom Test` / `Kimi Downstream` / `Sglang Downstream` is `skipped` AND the diff touches a downstream-consumed op, coverage is missing.
Real example (aiter#3459): a DeepSeek-V4 128-head MLA decode kernel passed Aiter Test (success) with Atom Test SKIPPED and no `ci:*` label; after merge the Atom Test went red — the MLA change broke ATOM, invisible pre-merge.
→ `🔴 E4: [op] is consumed by [ATOM/SGLang/vLLM] but its downstream CI is skipped — add ci:all (or the minimal ci:atom/sglang/vllm) and require it green before merge`

**E5 — Stable core-API change needs owner sign-off, not just CI + one approve** 🔴
Modifying the BEHAVIOR / SIGNATURE / DEFAULT DISPATCH / NUMERIC SEMANTICS of a long-lived, widely-consumed API — `fused_moe.py`, `mla.py`, `ops/attention.py`, `ops/mha.py`, `ops/quant.py`, `gemm_op_a8w8.py`, `moe_op.py`, `jit/core.py` — must not be self-merged by a contributor or landed on a single reviewer's approval. These are downstream contracts; green CI (even `ci:all`) only covers the models/shapes it knows, not every downstream version or call path — necessary but not sufficient.
Trigger: diff changes the behavior/signature/default-path of a Step-4 Tier-1/Tier-2 file — NOT a pure-additive, arch-gated, behavior-preserving change (those are exempt; see E4 step 1).
Who signs off: aiter has **no CODEOWNERS file**, so ownership is de-facto — the top committer of the path is the effective gatekeeper:
`git log --format='%an' -- <file> | sort | uniq -c | sort -rn | head`
For `fused_moe.py` / core MoE dispatch this is currently @valarLip (top committer, and the maintainer who reverted #3593 and gates MoE PRs). Re-derive per file — MLA / attention / quant may have a different top committer.
**The reviewer must proactively notify the owner — do not wait for them to notice the PR.** Post a PR comment that @-mentions them (e.g. `@valarLip`) with a one-line summary of the contract change and an explicit request to approve before merge. Passive "someone should sign off" is not enough; the finding is not resolved until the owner has been actively pinged and has responded. Do not settle for a revert after merge.
Real example (aiter#3593): a `fused_moe.py` env knob merged on CI + one approval, then reverted by a maintainer within the hour — it should have had owner sign-off before merge.
→ `🔴 E5: [file] is a stable downstream-facing contract — do NOT self-merge. **Reviewer must @-mention the de-facto owner (git top-committer; @valarLip for fused_moe) in a PR comment requesting explicit sign-off** before merge, on top of ci:all`

---

### F — Resource Duplication
_"The change pins the same data twice on GPU without freeing the original."_

**F1 — New weight variant alongside original** ⚠️
New `w13_weight_preshuffled` / `w_quantized` stored as a new attribute alongside `w13_weight`: both pinned simultaneously → double HBM for that weight.
Real example (ATOM#1469): valarLip: "this will make us pin double weight."
Check: is the original freed after the new variant is created?
→ `⚠️ F1: [new_attr] stored alongside [original] — doubles HBM; is original freed?`

---

### G — Multi-Stream Synchronization
_"Written on stream A, consumed on stream B — no sync between them."_

**G1 — Missing HIP/CUDA stream synchronization** 🔴
HIP/CUDA streams execute concurrently by default. A tensor produced on stream A and consumed by a kernel on stream B without an explicit sync between them causes the consumer to read garbage — no crash, no error, silent wrong output.
Trigger: diff introduces a non-default `torch.cuda.Stream`, passes an explicit `stream=` argument to a kernel, or prepares buffers/weights on a side stream that are later consumed during forward pass on the compute stream. Check: is there `stream.synchronize()`, `stream.wait_stream(other)`, `hipEventRecord` + `hipStreamWaitEvent`, or `torch.cuda.current_stream().wait_stream(other)` between the last write on stream A and the first read on stream B?
→ `🔴 G1: [tensor] written on [stream A] consumed on [stream B] without sync — add stream.wait_stream() or hipStreamWaitEvent`

**G1b — Blocking queue.get() without timeout in production serving code** ⚠️
`queue.get()` without `timeout=` in a worker or service thread that depends on an external producer (decode loop, stream consumer, request handler). If the producer exits abnormally, the worker blocks forever — no crash, no log, hung process.
Trigger: `queue.get()` or `asyncio.Queue.get()` inside a `while True:` worker loop in production serving paths (entrypoints, engine loop, scheduler) without `timeout=` and without a corresponding `except queue.Empty` / `asyncio.TimeoutError` handler or a `done` flag.
Exception: test code, CLI tools, or one-shot scripts where a hang is detectable (CI timeout, interactive TTY).
→ `⚠️ G1b: [worker] blocks on queue.get() without timeout — add timeout= and handle Empty/TimeoutError to survive producer failure`

---

### M — Multi-GPU Tests
_"One process group per world size, dtype and scenario — and CI pays for every one of them."_

**M1 — A multi-GPU test's default run starts more than one process group** 🔴/⚠️
CI runs every file under `op_tests/multigpu_tests/` one after another, at its default arguments, in one 8-GPU job with a 120-minute step timeout. Each process group costs seconds: spawn the ranks, import aiter, build the groups and the custom all-reduce IPC buffers. Tests that start one group per world size, dtype or scenario pushed that job past its timeout on every run of 2026-12-07 and 2026-12-08. All 13 runs stopped at 120.2 min, and the files after `test_fused_ar_rms_per_group_quant.py` never ran.
Real examples:
- aiter#5799 (`test_custom_allreduce_capture_registration.py`) starts 29 groups: TP 2/3/4/8 × 9 scenarios, one Pool each.
- aiter#5461 (`test_flydsl_one_shot_allreduce.py`) starts 27: one Pool per sub-test, × TP 2/4/8.
- aiter#7469 made CI run `test_attention_a2a.py` twice with `-w 2 4 8`, which overrode the file's default; the file went from 12.6 to 24.4 min.

The convention, in `aiter/test_common.py`:
- Parse with `add_multigpu_args(parser, tp_choices=..., dtypes=...)` and read the result with `tps, dtypes = resolve_multigpu_args(args)`.
- The default run uses one world size and one dtype. The world size is 8 on gfx9 and 4 on gfx1250, capped at the GPU count. Every case of the default run runs inside ONE process group: the worker loops over the cases, as the worker of `test_fused_ar_rms_lamport.py` does.
- `--full` runs every world size, dtype and scenario, and may start one group per combination.
- CI never passes `--full` or a list of world sizes.

**Evidence:** `$WORK/mgpu_tests.txt` lists, for each changed file:
- whether it uses the helper;
- its dist-init call sites;
- every process launch of the default run, with the loops around it. A launch is marked `+` when this PR wrote it or a loop around it, and `pre-existing` otherwise. A loop over a name bound from `resolve_multigpu_args` is marked one-item.

It also lists the lines this diff adds to `.github/scripts/aiter_test.sh` for multi-GPU tests.

Fire 🔴 when:
- (a) a test file this PR **adds** has more than one launch in its default run, or a launch inside a loop that is not marked one-item;
- (b) this PR adds such a launch or loop (`+`) to an existing file;
- (c) this PR makes CI pass `--full`, pass a list of world sizes, or run the same multi-GPU file a second time.

Fire ⚠️ when a test file this PR adds does not use `add_multigpu_args` / `resolve_multigpu_args`, or hardcodes its world sizes or dtypes instead.

FP self-check:
- `pre-existing` launches and loops belong to a legacy file that has not been migrated yet. They are not this PR's violation, so do not fire; mention them once at most, as non-blocking.
- A launch marked `[--full only]` is not in CI's run.
- The collector already drops a `Process(...)` per rank inside `for rank in range(world_size)`.
- A test launched by `torchrun` starts one group per process by construction, so it shows no launch. Judge its CI invocation instead.
- A control-plane test whose subject is group creation itself (`test_init_dist_env.py`, `test_reuse_identical_rank_groups.py`) may need several groups. Fire ⚠️ only, and ask whether CI needs every scenario.

→ `🔴 M1: [file] default run starts [N] process groups ([launch] in [loop]) — run every default case in one group and move the [world-size/dtype/scenario] sweep behind --full (add_multigpu_args / resolve_multigpu_args)`
→ `⚠️ M1: [file] parses its own world sizes/dtypes — use add_multigpu_args / resolve_multigpu_args from aiter/test_common.py`

**M2 — No `--full` result in the PR description for a changed multi-GPU test** 🔴
CI runs only the default run of each multi-GPU test (M1). Nobody else runs the full sweep, so the author has to run it, and the PR description is where that run is kept. Without it, the cases CI skips are unverified for this change, and the next PR touching the test has no baseline.
Trigger: the PR adds or changes a file under `op_tests/multigpu_tests/` (family `multigpu-test`) that has a `--full` mode. `$WORK/mgpu_tests.txt` says `full mode: ... M2 applies` for such a file. M1 requires a new test to have one.
A legacy file with `full mode: none` has not been migrated yet. Its default run is its whole sweep and CI runs it, so M2 does not apply to that file; do not fire.
Check: `$WORK/mgpu_tests.txt` lists every line of the description that mentions `--full`. Fire when:
- no line mentions `--full`;
- the lines show the command but no result: a summary table, pass/fail per case, or the tail of the log;
- the result is for a different file than the one this PR changes;
- the run does not name the GPU and the world sizes it used, or was taken on a different arch than the change targets. A gfx1250-only path measured on gfx950 says nothing.

An example of the shape to ask for is aiter#8899's description: `test_fused_ar_rms_lamport.py -t 2 4` at the default sizes, bf16 and per-token FP8, on MI450X. It reports 156 cells with bitdiff 0 and error 0, plus the mixed sequence at 2 and 4 ranks.
FP self-check: a change that does not touch what the test runs (a comment, a docstring, a log string) needs no new full run. Say so instead of firing.
→ `🔴 M2: no --full result for [file] in the PR description — run python3 [file] --full on [arch] and paste the command, the GPU, the world sizes and the result table`

---

### Performance Evidence (always check)

**P1 — Perf PR without benchmark numbers** ⚠️
Trigger words: perf, optimize, fuse, faster, improve, +X%, replace kernel, OOM fix that changes algo.
Description must have numbers with units (ms, tokens/s, TFLOPS, %, speedup). Screenshots ≠ numbers.
Exception: PRs adding benchmarks/tests for existing ops without claiming improvement.
→ `⚠️ P1: perf claimed — no benchmark numbers with units`

**P2 — Benchmark covers only toy shapes** ⚠️
Numbers exist but only for M≤256, only 1 token, or one model.
Production: DSv4 E=385/topk=7, GPT-OSS 120B, Kimi-K2.5; token range 1→16384.
Staleness guard: the production config list is a snapshot — verify current E/topk/hidden and the model roster from the model registry or a recent benchmark before asserting what counts as "production".
→ `⚠️ P2: benchmark missing production shapes — [what's absent]`

**P3 — Perf claim not reproducible** ⚠️
Missing: test script, ROCm version, GPU model, TP config, model checkpoint.
→ `⚠️ P3: perf claim missing reproduction info — [what's absent]`

**P4 — TP split shapes not covered** ⚠️
New attention / norm kernel tested only at full head count (TP=1 equivalent). At TP=4/8, `num_heads_q` / `num_heads_k` per device is divided by TP. A kernel that passes at H=128 may OOB at H=32 (TP=4) if shape math doesn't account for the split.
Trigger: new kernel taking `num_heads_q` / `num_heads_k`; PR test shows only one head count without a TP=4 or TP=8 variant.
→ `⚠️ P4: test covers only TP=1 head count — verify at num_heads÷TP=4 (e.g., [128→32])`

**P5 — Benchmark hides a cost real users pay on every call or cold start** ⚠️
The perf claim is measured with the timing window drawn so a *recurring* production cost is excluded: a first-call JIT compile on a path that is NOT cached across calls, or a setup step that runs on the live stream inside the timed region on every cold start. If that cost is real and recurring, omitting it can turn a net regression into an apparent speedup.
Do NOT fire on a genuinely one-time, amortizable setup that production pays once at model init — excluding weight shuffle/preshuffle, model weight loading, or a first-call JIT whose result is cached forever from steady-state per-call latency is CORRECT methodology, not deception. `warmup_iters` before a steady-state loop is standard and by itself is not P5.
FP self-check (do this before firing): is the excluded cost paid **once per deployment** (amortizable → do NOT fire) or **again on every call / every cold start / inside the timed stream** (→ fire)? If you cannot show it recurs, do not fire.
Counter-example (does NOT trigger P5): aiter#4166 preshuffles the static weight once outside the timing loop and honestly reports a geomean 0.69x result — a correct steady-state benchmark, not a hidden cost. Charging that one-time shuffle against a single call to manufacture a "regression" is itself the false positive this rule must avoid.
→ `⚠️ P5: timing window excludes [cost] that recurs per call / per cold start — re-run including it, or confirm it is one-time amortizable`

**P6 — Kernel change whose cost nobody measured** ⚠️
P1–P5 all grade the numbers *the PR supplies*. None of them produces a number, so a kernel PR can clear the whole Performance block on the strength of a table nobody re-ran. Correctness evidence does not cover this: `correctness_repo_tests: pass` means the kernel computes the right values and says nothing about how long it takes.

**Where the measurement now comes from.** The validator has a `perf` stage. When it runs, it times the target on base and on head back to back on the same locked GPU — base with the patch reversed out on the same worktree — and reduces the pair to `median_ratio`, the head speedup over base, oriented so `<1` is always a regression. That is a deterministic result, not an advisory one: below `threshold` (default 0.95, over ≥3 matched rows, both sides exiting cleanly) it writes a `should-fix` finding and the report's verdict becomes `NEEDS_WORK`. Read it out of `stages.perf`; do not re-derive it.

Trigger: Step 1's triage printed `perf triage: REQUIRED` — i.e. the PR changes runtime surface — **and** the head-matched report carries no usable `stages.perf` (absent, or `status: skip`). That is the gap P6 exists to name. If `stages.perf` is `pass` or `fail`, the measurement happened; report the number and do not fire.

Why the stage skips, and what each case means for the card:
- **no benchmark entry point in the target** — the honest common case (26 of aiter's 123 `op_tests/` targets have no timing harness at all). Fire P6, and say the target cannot be timed as written.
- **the PR adds the target** — base has nothing to compare against. Fire P6 with that reason; a head-only number is not a comparison.
- **nonzero exit on either side** — deliberately never a regression, because a truncated log yields a meaningless ratio. Fire P6 and treat the crash as the more interesting finding.
- **fewer than 3 matched rows / no shared timing column** — the two sides measured different things. Fire P6.

**The measurement that counts is base vs head, on this box, back to back.** Running only head against whatever baseline the PR chose reproduces the PR's own comparison; it cannot show a regression, and it silently inherits any staleness in that baseline. When the stage could not run, Step 1 prints the exact two-command manual form for the triaged target.
What to report: the shapes measured, both sides' numbers with units, and the delta. If nothing ran, say why — no idle GPU, no benchmark entry point, arch not available here — and mark every perf statement in the card `[inferred]`.
FP self-check: do NOT fire when the triage says NOT REQUIRED (no runtime surface), when `stages.perf` is `pass`/`fail`, when a manual measurement was taken and reported, or when the PR's own harness is the thing under test and has no steady state to measure. A single sample on a shared box is weak evidence — report the spread or the sample count rather than one number.
Real example (aiter#4538): a FlyDSL kernel whose entire justification was perf was reviewed to `Validation: PASS` with zero timing data; the perf finding stopped at "reviewer should ask", and a maintainer had already posted on the PR that a competing kernel beat it. Measuring afterwards took two `--scenario bench` runs and showed the fused path is where the PR's gain comes from — which the review should have carried in the first place. That gap is what the `perf` stage now closes automatically.
→ `⚠️ P6: kernel changed and no base-vs-head timing exists — [why the perf stage could not run]; measure [target] on both sides, or mark the perf findings [inferred]`

---

### Housekeeping (quick scan)

| Check | Trigger | Flag |
|---|---|---|
| Temp script committed | `.sh`, `runperf*.py`, `test_local_*.py` in diff | `⚠️ HK1: [file] looks temporary — remove before merge` |
| Unrelated files | Files with no connection to PR purpose | `⚠️ HK2: [file] appears unrelated` |
| `sys.path` at module level | `sys.path.insert(` / `sys.path.append(` in non-test `.py` | `⚠️ HK3: sys.path mutation — use relative imports` |
| kpack:1 in gfx950 config | `kpack: 1` in added YAML/CSV for gfx950 | `📝 HK4: kpack:1 on gfx950 is anti-pattern` |
| N-th op variant | 3rd+ variant of same op family | `📝 HK5: consider unified API — [N]th variant of [op]` |
| No UT for new op | New Triton/HIP op, no `op_tests/test_*.py` | `📝 HK6: new op needs UT following aiter-op-test format` |
| TODO/stub in new path | `# TODO`, `# FIXME`, `raise NotImplementedError`, lone `pass` on a `+` line inside a new branch | `⚠️ HK7: [location] — incomplete implementation in new code path` |
| `develop=True` on new op | `@compile_ops(..., develop=True)` in added code | `⚠️ HK8: develop=True bypasses JIT cache — remove before op leaves experimental` |
| New permanent env-var knob | `os.environ.get("AITER_...` on a `+` line that adds a lasting behavioral flag | `⚠️ HK9: new env-var knob [NAME] — aiter generally rejects permanent env flags (AITER_MOE_FORCE_BF16_ACT in #3593 was reverted by #4225); prefer auto-deriving from dtype/arch/shape. Acceptable only as a temporary rollback kill-switch (see D2), and then must be documented.` |
| Test reference dtype promotion | New test reference impl uses Python float literal (`1.0 + weight`, `0.5 * x.float()`) or explicit upcast (`.to(torch.float32)`, `.double()`) promoting to fp32 while kernel runs in bf16/fp8 — comparison calibrated against wrong-precision baseline | `⚠️ HK10: reference [fn] promotes to fp32 — cast back to [kernel dtype] before comparison` |
| New test lands where CI never runs it | `$WORK/ci_coverage.txt` names it: a new `test_*.py` outside `op_tests/*.py` (maxdepth 1) and outside `op_tests/triton_tests/**`, or under a label-gated directory | `⚠️ HK12: [file] is never run — [reason from ci_coverage.txt]. Move it to op_tests/ (top level) or op_tests/triton_tests/, or say in the PR that the code is manually tested. 9% of open PRs add one; op_tests/flydsl_tests/ is scanned by no workflow and op_tests/multigpu_tests/ (29) needs the `multigpu` label.` |
| New `test_*.py` pytest collects nothing from | New `op_tests/**/test_*.py` written as a `main()` script — no `def test_`, no `class Test` — and the PR adds no other collectable test | `📝 HK12b: [file] is named like a test but pytest collects nothing from it. Secondary to HK12: check where it lives first, since a file in an unscanned directory does not run whatever it contains.` |
| New third-party dependency | New package in `requirements*.txt`, `setup.py`, `pyproject.toml`; or new top-level `import [pkg]` not already a project dep. Exception: ROCm system packages (`amdsmi`, `hip`, `rccl`) are intentionally not on PyPI — flag only if there is no `try/except ImportError` guard AND no comment explaining the ROCm-only dependency | `📝 HK11: new dependency [pkg] — add to requirements, or add try/except ImportError with a comment for ROCm system packages` |
| f-string inside a logging call | `logger.<level>(f"...")` or string concatenation as the message, on a `+` line | `⚠️ HK13: eager f-string at [location] — pass the values to the logger (logger.info("x=%s", x)) so the message is only built when the record is emitted` |
| Numeric specifier on a value that can't take one | `%d`/`%f` on a `+` line whose argument can be None, a bool, or a tuple | `⚠️ HK14: %d/%f on [arg] raises at log time and logging prints "--- Logging error ---" to stderr instead of failing the test — use %s` |
| Logger call wrapped in a debug flag | `if DEBUG_MODE:` (or similar) whose body is only logger calls, or a hand-rolled `logger.setLevel(` after import | `📝 HK15: use logger.debug() and run with AITER_LOG_LEVEL=DEBUG instead of guarding the call. setLevel() after import only moves the logger, not its handler, so the records still never appear` |
| Failure diagnostics logged below WARNING | `logger.info(`/`logger.debug(` on a `+` line reporting a mismatch, NaN, "FAILED", or the detail behind a nearby `assert` | `⚠️ HK18: pytest pins AITER_LOG_LEVEL=WARNING, so this detail is invisible in CI exactly when it is needed — log it at warning/error, or put it in the assertion message` |
| Test logs its verdict instead of asserting it | `if <ok>: log("...pass") else: log("...fail")` with no assert on the same condition | `⚠️ HK19: [test] cannot fail — assert the condition; the log is not a check` |
| `print()` for diagnostics in new test code | `print(` on a `+` line in `op_tests/**/test_*.py` | `📝 HK16: [location] prints — assert instead, or route it through the aiter logger with % placeholders` |
| Root logger reconfigured at import | `logging.basicConfig(` on a `+` line outside `__main__` | `⚠️ HK17: basicConfig at import puts the whole process's root logger at that level — use the aiter logger` |
| Submodule pinned to non-upstream commit | Diff changes a `3rdparty/*` submodule pin. Check only against the canonical upstream, never `git branch -r` (it includes forks and stale refs): (1) take the URL from the **base** `.gitmodules` (a head-side URL change is itself a finding); (2) `git -C <sub> fetch --prune --no-tags <url> '+refs/heads/*:refs/hk20/heads/*'` (`--prune`, or a branch deleted upstream since the last review still clears the pin); (3) `git -C <sub> cat-file -e <new-hash>^{commit}`; (4) `git -C <sub> for-each-ref --contains <new-hash> refs/hk20/heads/`. 🔴 only when (2)–(3) succeeded, the repo is not shallow (`rev-parse --is-shallow-repository` is `false`) and (4) is empty. A failed fetch, a shallow repo or a missing object is **inconclusive**, not clean and not 🔴 | `🔴 HK20: [submodule] pinned to [hash] which is not on any [canonical-url] branch — personal/local commits can be gc'd or become unfetchable, breaking all downstream git submodule update. Merge the commit into upstream (e.g. CK develop) first, then repin to the official commit. Ref: PR#5708 pinned composable_kernel to a personal commit (1f66d862) not on CK develop, while PR#4620 correctly pinned to a develop commit (af9e1d1f).` / inconclusive: `⚠️ HK20: could not verify [hash] against [canonical-url] ([fetch failed / shallow / object missing]) — confirm it is on an upstream branch before merge` |

---

### T — Triton / Gluon Kernel

_"The kernel is written in Python, so the C++ rules never look at it."_

These fire only on `aiter/ops/triton/`, `_triton_kernels/`, `_gluon_kernels/`, `/gluon/`.
Triton is already 195 of 600 open aiter PRs and rising, and the generic families say almost
nothing about them — `ops-wrapper` fires on 88% of Triton PRs and `modified-kernel` on 79%,
which is a label, not a triage. Each family below fires on at most 52% of Triton PRs.

**T1 — `tl.load` / `tl.store` with no `mask`** 🔴 (⚠️ if the bound is provably a multiple of the block)

Trigger: a `tl.load(...)` or `tl.store(...)` whose args contain no `mask=`. Present in 23% /
19% of Triton PRs respectively. Triton does not bounds-check; an unmasked access at the tail
tile reads or writes past the tensor. Reading garbage is the quiet version, writing is the
one that corrupts a neighbouring allocation.
FP self-check: masking is unnecessary when the axis length is a `tl.constexpr` multiple of
the block, or when the pointer arithmetic is already clamped (`tl.minimum`, `% n`). Confirm
which, and say so — do not fire on "no mask" alone.
→ `🔴 T1: tl.load at [file:line] has no mask; [dim] is not a multiple of [BLOCK] so the last program reads [n] elements past the end`

**T2 — `mask=` with no `other=`** ⚠️

Trigger: `tl.load(..., mask=...)` and no `other=`. 10% of Triton PRs. The masked-off lanes
default to zero — usually fine for a sum, wrong for a max/min reduction (zero beats a
negative running max) and wrong for any accumulator seeded from the load.
Check what consumes the loaded value before clearing this.
→ `⚠️ T2: masked load at [file:line] feeds a max-reduction with no other=-inf; padded lanes win the max`

**T3 — `num_warps` / `num_stages` carried over unre-tuned** ⚠️

Trigger: `num_warps` / `num_stages` / `num_ctas` in added lines. 50% of Triton PRs — the
single most common Triton edit. These are per-shape and per-arch: a config tuned on gfx942
is not tuned for gfx950, and one copied from a sibling kernel with a different BLOCK is not
tuned at all. `num_stages` above what LDS can hold silently drops occupancy rather than
failing.
This is a perf finding, so it needs perf evidence: without a base-vs-head number it is
`[inferred]` and phrased as a question, per Step 8.
→ `⚠️ T3: num_stages raised to [n] for [kernel] with no measurement on [arch]; is this tuned here or inherited from [sibling]?`

**T4 — AMD launch knobs hardcoded across archs** ⚠️

Trigger: `waves_per_eu`, `matrix_instr_nonkdim`, `kpack`. 34% of Triton PRs. These are
AMD-specific and MI300/MI355 differ; `matrix_instr_nonkdim` in particular selects an MFMA
instruction that must exist on the target arch.
→ `⚠️ T4: matrix_instr_nonkdim=[n] set unconditionally; gfx950 [does/does not] have that MFMA shape`

**T8 — Launch knob hardcoded in kernel source instead of the config system** ⚠️

Trigger: `waves_per_eu=`, `matrix_instr_nonkdim=`, `kpack=`, `num_stages=`, `num_warps=`,
`num_ctas=` set to a literal in kernel launch code rather than in the tuned-config
JSON/CSV. 11% of open PRs. Config files and `op_tests/` are exempt: a literal in a JSON is
the config system working, and a test pinning a knob pins it deliberately.

T4 is the cross-arch case — the same value forced onto every arch. T8 is the single-arch
case and a different failure: the config system exists so that a tuning sweep and the code
disagree loudly, and a literal in the source is invisible to the sweep. The next sweep
either overwrites it or fights it, and neither is visible in a diff.

Real example (aiter#5137): `waves_per_eu=2` written into `pa_decode.py` with a six-line
justification comment, reverted on one review comment — "Please change the config file
jsons instead of hardcoding it in the code waves_per_eu=2". The justification was not the
problem; the location was.

FP self-check: a knob read from a config (`num_warps=config["num_warps"]`, `**cfg`) is the
correct shape. So is a literal inside a `triton.Config(...)` entry that IS the tuned table.
→ `⚠️ T8: [knob]=[n] hardcoded in [file] — move it to the tuned config so sweeps can see it`

---

**T5 — accumulator precision** 🔴

Trigger: `tl.dot(`, `allow_tf32`, `input_precision`, or a named accumulator (`acc += `,
`acc = tl.zeros`). 19% of Triton PRs. A bare `.to(tl.float32)` used to trigger too and was
20 of 54 firings, every sampled one an upcast on a load, a store or a quantisation max --
which is the correct direction, not the loss this rule is about.
Two failure shapes: an accumulator left in fp16/bf16 over a long K loop loses the tail of the
sum, and `tl.dot` inputs downcast to save registers change the result silently. On fp8 paths
check the scale is applied in fp32, not after a downcast.
→ `🔴 T5: acc declared [dtype] over K=[n]; at [scale] the running sum loses [x] — accumulate in float32 and cast once at the store`

**T6 — grid and `program_id` disagree** 🔴

Trigger: `grid=lambda`, `tl.program_id`. 24% of Triton PRs. `tl.cdiv(` used to trigger it
and is just ceiling division: all 7 firings it alone produced were a tile count, a
block-pointer `shape=`, a mask bound or a loop bound. The launch grid is
computed on the host and the tile mapping inside the kernel; nothing checks that they agree.
A `cdiv` on the host with a kernel that assumes exact division leaves the tail tile
unprocessed — output is correct everywhere the tests look and wrong in the last block.
Check the host grid expression against every `program_id` axis, including which axis is which
after a swizzle.
→ `🔴 T6: grid is cdiv(M,BLOCK_M) x cdiv(N,BLOCK_N) but the kernel derives pid_n from pid // grid_m using the pre-swizzle grid_m; tiles [range] are never written`


## Tiering

**A C++ header is Tier 2 when 10 or more translation units include it.** Step 4's tiers were
all Python — "can `import aiter` still succeed" — so a review of a pure C++ PR reached the
gate with nothing to declare and passed on a single `NONE` line. aiter#5273 rewrites a quant
kernel and changes `csrc/include/aiter_opus_plus.h`, which 18 translation units include, and
Step 4 exerted no force on it whatsoever.

The threshold is measured, not chosen. Over 600 open PRs, fan-in >= 10 puts 56 diffs into
tier 2 (9.3%) beside the Python table's 137 (22.8%); >= 20 drops to 47 and excludes
`aiter_opus_plus.h` at 18, and no touched header sits between fan-in 20 and 50 — so the
choice is this band or only the three giants. It is counted from the tree rather than listed
for the reason D9's body already records: a list goes stale, and a header that becomes widely
included later joins on its own.

One exemption, by name, because there is exactly one of its kind: `rocm_ops.hpp`, the pybind11
op registry. Fan-in 104, changed in 36 of the 600, and every one of those changes is a
mechanical append for a new operator. A tier-2 rule that fires on all 36 teaches the reader to
skip it.

**Why `aiter/ops/*.py` is Tier 3 and not Tier 1**: by the Q1 test it looks like Tier 1 —
`__init__.py` does `from .ops.xxx import *`, so breaking any one of them breaks `import aiter`.
But there are 200+ files under `aiter/ops/`, and putting every single-kernel wrapper in the
same tier as `jit/core.py` empties the tier of meaning: measured over 597 open PRs, a Tier-1
rule written that way fires on 71% of them and the mandatory assessment stops being performed
at all. A wrapper's real blast radius is its own op, which is Tier 3; the import-chain risk it
does share with Tier 1 is covered by the B6 export check `triage.py` attaches to the
`ops-wrapper` family. Reserve Tier 1 for the two files whose failure mode is *every* op.

## Refutation

Step 7.6 attacks each finding before it is reported. What to attack, in the order that has
actually killed things here:

1. **The premise.** aiter#5072 reported 125 of 174 tuned-config rows as unreachable, marked
   `[verified]`, reasoning about `getPaddedM`'s padding chain. `get_CKGEMM_config` loops
   `for gl in [None, 0, 1]` — exact M is tried first, so those rows are reachable and the
   finding was false. Ten seconds in the lookup function would have ended it. Read the code
   the claim depends on, not the code the claim is about.
2. **The tree you read.** A local worktree is not the merge target. Anchor line numbers with
   `git show <base>:<path>`; `base_head.txt` has the sha.
3. **Reachability.** Can the trigger you named actually occur, or does something upstream
   already prevent it — a caller that never passes that value, a guard added since, an arch
   gate?
4. **Suspicion versus defect.** "This looks wrong" is not a finding. If you cannot name
   inputs that produce a wrong result, it is a question, and 📝 is where questions go.
5. **Severity.** A 🔴 asserts a wrong result or a crash. Without a reachable triggering case
   it is ⚠️ at most.

Write one line per attempt to `$WORK/refutations.txt`:
`RED|WARN|NOTE SURVIVED|KILLED -- what you opened and what it said`. Name a file, a symbol
or a command. "I checked" is rejected by the gate, because a refutation nobody can repeat is
not one.

**This is the weaker of the two tiers, and the numbers say how much weaker.** Across 200 PRs
in four waves, Step 7.6 killed 260–280 candidates per 50 PRs before they reached a card — and
28% of what survived it was still killed by an independent reader told the findings were
false until defended. Four rounds of fixing the tooling moved the gate pushbacks from 64 to
33 and the completion rate from 47/50 to 49/50, and moved that 28% not at all. Refuting your
own finding catches a premise you never tested. It does not catch a conclusion you are
committed to, and instructing yourself more firmly is not a substitute for a reader who was
never committed.

That is why Step 7.7 is a step and not a suggestion. It needs no ability to spawn anything:
hand over the card, the diff and the merge-target path with none of your reasoning attached,
and record what comes back. When no such reader exists, say so on the card — a review that
had one and a review that did not are different objects, and a reader of the card cannot
tell them apart unless it is written down.

**A caveat that belongs next to that 28%:** it is the rate at which an adversary instructed
to assume falsity judged a finding dead. That adversary has not itself been audited, so the
number is an upper bound on the error rate, not a measurement of it. And it is not the bar
in § Promotion bar, which asks about false *clearance* — reporting nothing when something is
wrong. That number has never been measured here at all.


## Promotion bar

This skill is advisory now and stays advisory until both conditions below hold. Neither holds today,
so no part of it may gate a merge.

- **False clearance is measured and near zero for every family that raises a red verdict.** The
  number that matters is not recall, and not a spot check: it is the rate at which the tool reports
  nothing wrong when something is wrong. No committed replay corpus establishes it, so that number
  does not currently exist.
- **The judgement relied on is not an LLM's.** An LLM judgement never gates a merge, whatever its
  measured accuracy. Only a reproducible blocker carried by a head-matched `validation_report.json`
  may gate, because the report ships its reproducer with it.

Until then `🔴 HIGH RISK` requests human attention and nothing more. Whoever proposes a rule edit as
an improvement, or proposes letting this tool gate a merge, owns building the corpus and measuring
against it. This bar lives in the header rather than in an issue because a header is read on every
use and an issue sinks.

---
