# aiter/moev2

## Status / ownership

`aiter.moev2` is under active development (the MoE v2 migration) and no path has
graduated. Owners: @qli88. Please coordinate with them before changing:

- any file under `aiter/moev2/`. The legacy MoE path runs helpers that live here:
  `policy.py`, `shapes.py`, `segments/defaults.py`, `segments/sort.py`, `ck_moe_stage1`
  and `_require_shuffled_gfx950_fp8` in `segments/ck.py`, `asm_stage1` in
  `segments/asm.py`, `execute/metadata.py`, `execute/output.py` (moved from
  `aiter/fused_moe.py`, which re-exports them) and the table helpers in
  `dispatch/tuned.py`. `aiter.fused_moe` also re-exports `routing/topk.py` and
  `reference/torch_moe.py` for its callers and tests. Changes must keep legacy behavior;
- the hook sites in `aiter/fused_moe.py` (comments starting `NOTE: aiter.moev2`);
- legacy code that `aiter.moev2` copies instead of calling, where a fix must be mirrored:
  the validation of `_fused_moe_impl` and its dispatch key (`execute/executor.py`,
  `api.dispatch_key`), the rest of `_fused_moe_impl` and `fused_moe_2stages` (the
  segments' `execute` and `check_call`: `segments/stage.py`, `sort.py`, `quant.py`, and
  each stage family's `stage1_args` / `stage2_args`),
  `get_2stage_cfgs` (`dispatch/resolver.py`, `dispatch/ranking.py`), and the arguments
  `fused_moe` passes to `fused_moe_` (`api.op_call`);
- what v2 reads to decide a call. `dispatch/call_cache.py` caches the decision per call
  signature, so a parameter added to `fused_moe`, `fused_moe_` or `fhmoe_` needs its
  class in `call_cache.PARAMS`, and a new input of the decision (an environment
  variable read per call, process state) must be added to the signature (environment
  variables through `call_cache.environment()`, read once until `tuned.clear_cache()`,
  or on every call with `AITER_MOEV2_ENV_READ=call`, which the GPU suites set),
  and a variable `policy.resolve_activation_dtype` reads to `call_cache.ACTIVATION_ENV`
  (`tests/test_moev2_call_cache.py` checks all three; the tests and the GPU harnesses run
  with `AITER_MOEV2_CALL_CACHE=check`).

Checks after a change on either side (`tests/moe_dispatch/`):

    python tests/moe_dispatch/snapshot.py --check        # legacy dispatch unchanged
    python tests/moe_dispatch/snapshot.py --update       # after an intended change; paste its output into the PR
    python tests/moe_dispatch/differential.py --check    # v2 plans equal legacy's (CPU)
    python tests/moe_dispatch/coverage_checks.py --check # coverage report, segment reach
    python tests/moe_dispatch/ranking_checks.py --check  # every key in one ranking entry
    python tests/moe_dispatch/key_checks.py --check      # key round trip, tuned lookup
    AITER_MOEV2_GPU_DIFFERENTIAL=1 python -m pytest tests/test_moev2_differential.py  # outputs (GPU)
    python tests/moe_dispatch/gpu_suites.py --path a8w8_pt --compare                   # GPU suites, off vs v2

## Overview

MoE v2 rebuilds `fused_moe` dispatch and execution from small parts: a problem
description, segments (one per kernel family) and a plan that chains them. It lives
next to the legacy code (`aiter/fused_moe.py`, `aiter/fhmoe.py`,
`aiter/fused_moe_bf16_asm.py`) and takes over one group of calls (a *path*) at a time.

- `AITER_MOEV2` selects the paths: unset runs the graduated paths, `off` none, `on`
  every registered path, and `a8w8_pt,a4w4` exactly the listed ones. No path is
  graduated, so by default every call runs the legacy code.
- `aiter/moev2` never imports the legacy MoE modules; the legacy modules may import from
  it (`tests/test_moev2_imports.py` enforces this).
- Helpers that both sides need are moved here verbatim and imported back into
  `aiter/fused_moe.py` under their old names, so existing imports keep working.
- GPU arch. `chip_info` asks runtime dispatch to use `get_gfx_runtime()` (the device).
  `get_gfx()` follows `GPU_ARCHS` and, when that lists several archs, returns the last
  one, so on a GPU that is not the last `GPU_ARCHS` entry the two differ (e.g. a
  `GPU_ARCHS="gfx942;gfx950"` build run on an MI300X with `GPU_ARCHS` still set). Legacy
  reads `get_gfx()` at runtime sites. Where v2 stands:
  - Kernel choice, fixed in v2 (a deliberate difference from legacy): the paths claim
    calls and pick tuned rows, ranking entries and 1-stage kernels by the device arch.
    Legacy picks 1-stage kernels by `get_gfx()` (`fused_moe_1stage_dict`), so it can
    choose another arch's kernels where v2 chooses the device's.
  - Predictions of a legacy refusal, `get_gfx()` on purpose: `local.legacy_grouped_gfx1250`
    and the arch check in `executor.a16w4_unsupported` decide whether legacy's grouped
    gfx1250 branch takes a call or legacy raises for an a16w4 call. They read what
    legacy reads, v2 declines those calls and legacy runs them as before.
  - Copies, `get_gfx()` as in legacy: the FLAT ASM arch assertion in
    `asm.fmoe_1stage` (`check_call`) and the ASM top-k condition in `routing/topk.py` (shared:
    legacy imports it). Not fixed; on the same inputs they decide as legacy does.

  No check covers the difference: the CPU differential simulates one arch at a time
  (both helpers return it) and the GPU runs use single-arch builds. Fix plan, one
  behavior change on both sides (step 7.1): switch every runtime `get_gfx()` read of
  legacy MoE and its v2 copies and predictions to `get_gfx_runtime()` together, then
  test a multi-arch `GPU_ARCHS` on a GPU that is not its last entry.

Status: ten paths are registered, none graduated: `a8w8_pt` (per-tensor fp8 and int8),
`a16w16` (unquantized bf16/fp16), `a8w8_ptok` (per-token fp8 and int8, and int4 weights
with fp8 activations), `a8w8_blockscale` (fp8 in 1x128 / 128x128 blocks), `a4w4`
(MXFP4 activations and weights), `a16w4` (bf16 activations into MXFP4 weights),
`a16wi4` (bf16 activations into int4 weights), `a8w4` (mxfp8 activations into MXFP4
weights), `mxfp8` (mxfp8 activations and weights) and `fhmoe` (FHMoE: the shared expert
as the last routed row, at the `fhmoe_` entry).

## How a call flows

1. The legacy `fused_moe` (entry `api`), `fused_moe_` (entry `op`) or `fhmoe_` (entry
   `fhmoe`) asks `paths.route_to_v2` whether an enabled path claims the call.
2. The path builds a `MoeProblem` from the call and resolves it to a plan: the tuned row
   if one applies (checked as the legacy code checks it), else the default ranking. If
   the row needs a kernel family the path has not ported, or the ranking sends the
   problem to legacy (or lists no feasible structure), the path returns `DECLINED` and
   the legacy code runs the call.
3. The executor runs the plan's segments in order.

Lifetime: *permanent* files stay after the migration. *To be removed* files exist only
for the migration and are deleted when every path has graduated and the legacy code
is retired (legacy `fused_moe.py` and `fhmoe.py` become re-export shims over
`aiter.moev2`).

## Package files

| File | Lifetime | Purpose |
|---|---|---|
| `__init__.py` | permanent | Package docstring: coexistence with the legacy code and the import rule. |
| `envs.py` | permanent; the `AITER_MOEV2` accessor is removed | `AITER_MOEV2` parsing, read once and cached (tests call `reload()`). |
| `paths.py` | to be removed | Path registry: `route_to_v2(call, entry)` picks the path for a call, `DECLINED` hands it back to legacy. Graduation can be scoped to archs, and `graduated_claims` keeps a format added to a graduated path behind `AITER_MOEV2` until its own gate. `Path.takes(problem)` names the dispatch keys a path runs, since one segment (CK) serves several paths. A path hooks one entry: `api` (`fused_moe`), `op` (`fused_moe_`) or `fhmoe` (`fhmoe_`); an entry hook builds the call only when `any_active(entry)`. Under `AITER_MOEV2=off` no migration module is loaded. Logs the selection once; with `AITER_MOE_EXPLAIN=1`, why an active path does not claim a call. |
| `api.py` | permanent; `op_call` and `dispatch_key` are removed | `aiter.moev2.fused_moe` with the legacy signature (always v2; raises when no path takes the call; like legacy, clears a registered presort when the call returns or raises); `build_problem` and `dispatch_key` (a call to its `MoeProblem` and legacy key; `dispatch_key` also takes FHMoE's forced activation format and dedicated table); `op_call` and `fhmoe_call` (the `fused_moe_` or `fhmoe_` arguments legacy passes, after its checks of the shared-expert arguments, raised as it raises them); `problem_from_key` and `fhmoe_problem` (a legacy key to its problem, with the shared expert for `fhmoe_`). |
| `problem.py` | permanent | `MoeProblem`: what one call must compute (formats, shapes, flags, never tensors). Round-trips the legacy `get_2stage_cfgs` key, so v2 can be compared with legacy key by key. `CallFacts` (`MoeProblem.call`, not in the legacy key): what legacy reads on every call besides the key (a stage 2 output over 4 GiB, four stage 2 environment variables, whether the activations and routing tensors suit the fused decode sort). |
| `hooks.py` | permanent; `legacy_kernel_bench` and `legacy_globals` are removed | Context managers for tests and benchmarks (kernel bench callable, sort implementation, `disable_fused_decode_sort_quant`) that replace assigning legacy module globals. `legacy_globals` forwards legacy's `kernel_bench_callable` and `_fused_decode_sort_quant_disabled` globals to v2's routing and runs when they are set, and otherwise leaves the v2 hooks as the caller set them. |
| `policy.py` | permanent | Activation quantization policy, moved from `fused_moe.py`: `resolve_activation_dtype`, `quant_remap`, `_normalize_mxfp4_activation_params`. |
| `shapes.py` | permanent | Shape helpers, moved from `fused_moe.py`: `get_inter_dim`, `nextPow2`, `get_padded_M`, `_is_row_major_2d`. |
| `routing/topk.py` | permanent | Top-k routing, moved from `fused_moe.py`: `fused_topk`. |
| `reference/torch_moe.py` | permanent | PyTorch reference MoE that tests check backends against, moved from `fused_moe.py`: `torch_moe`, `torch_moe_stage1/2`, the activations and the per-1x32 dequant helpers. |
| `dispatch/ops.py` | permanent | The MoE op chain that every plan covers: sort, activation quant, GEMM1, activation, intermediate quant, GEMM2, reduce. |
| `dispatch/buf.py` | permanent | Boundary formats between segments, and why a produced format cannot be read where another is required; a reader may accept any layout. |
| `dispatch/plan.py` | permanent | A plan: the segments that cover the op chain, with their parameters; `starting(op)` finds the segment whose span starts at an op, `covering(op)` the one whose span includes it. |
| `dispatch/kernel_names.py` | permanent | One parser for every kernel-name family in tuned tables; `parse(n).format() == n` for every shipped name. |
| `dispatch/tuned.py` | permanent | Tuned-table reader (shared with legacy `get_2stage_cfgs`), `lookup` with the legacy fallbacks (`lookup_with_tier` also gives the token tier the row was found at) and the AITER_FLYDSL_STAGE2_FP8=1 table (read through legacy's `cfg_2stages_stage2_fp8`, as the default table through `cfg_2stages`); `@cached` and `clear_cache()`, which reset every v2 cache together. |
| `dispatch/ranking.py` | permanent | The vocabulary of the default ranking table (`Entry`, `Region`, `match`, `when`, the named predicates) and its static checks that it is unambiguous and complete. Predicates include `fmoe_1stage` (a copy of the keys of legacy `fused_moe_1stage_dict`), `blockscale_1stage_kernel` (the kernel library's check that legacy calls), `flydsl_mxfp4` (legacy `use_mxfp4_flydsl`), the legacy CK-Tile branches, the MXMOE fallback and padding. Regions can mark a branch that stays on legacy, and can apply to untuned problems only. An entry without `shared` matches only problems without a shared expert. A condition list is tested in the order written, so a predicate runs only where legacy evaluates it. The grid check ignores a 1-stage plan a problem's entry lists nowhere (legacy reaches it there through tuned rows only), and counts the taken problems without a plan as hits of a region that names a legacy branch. |
| `dispatch/ranking_table.py` | permanent | The default ranking table itself (used when no tuned row applies) and the rules it follows: no overlapping entries or regions, a default for every problem, `prefer` or `legacy` in a region but not both, a feasible last structure, no dead regions. The g1u0 entries hand problems without a 1-stage fmoe kernel to the named legacy branch (CK or ASM). The `fhmoe` entry runs FlyDSL FHMoE 2-stage where legacy `use_mxfp4_flydsl` holds (elsewhere legacy raises). |
| `dispatch/resolver.py` | permanent | Resolves a `MoeProblem` to a plan in the legacy order, collecting the legacy log lines and raising where legacy raises (unshuffled fp8 CK weights on gfx950); declines rows for families no segment owns, post-reduction rows, 1-stage rows other than a named ASM kernel without a stage 2 (or whose `flat` legacy cannot parse) and a 1-stage plan with a finite SiLU limit (legacy raises), and says why. Like legacy, it takes the AITER_FLYDSL_STAGE2_FP8=1 row over the main row unless that row is of a smaller token tier, and, for a padded MXFP4 Silu/Gelu call without a row, the FLAT/EMSORT 1-stage row tuned at the logical width (then declines the call: the 1-stage ASM segment takes no padding, so legacy runs it). It runs the 1-stage ASM rows it keeps (FLAT ones on the pass-through sort) and, like legacy, retargets a 1-stage kernel tuned for the twin activation. Like legacy, it discards a post-reduction row for a weight layout that cannot use it, a 1-stage SiTUv2 ASM row on preshuffled MXFP4 weights (other than the gfx942 MXFP8 x MXFP4 kernel's), a 1-stage row for an activation the ASM kernels lack, a 1-stage SwiGLU OAI row the call cannot run (no kernel name, not `flat=1`, bias, a `swiglu_limit` other than 7.0, gate/up not separated GGUU) and a gfx942 MXFP8 x MXFP4 1-stage row the call cannot run (an activation other than SiTUv2, bias, `stage2_scatter`), warns, and falls back to the default heuristics; a dedicated table declines instead, as do the SiTUv2 rows legacy raises on. A key a dedicated table (FHMoE) has no exact row for is declined (legacy raises). A segment can decline a row it owns (`declines_row`), name the kernels its stage 1 runs without a tuned row (`default_kernels`), the stage-2 kernel it runs for tuned names (`stage2_kernel`) and `MOEMetadata` fields (`metadata_fields`). Stage segments are found by the op they cover, so a stage 1 may span more than GEMM1. A segment left out of every plan by its boundaries is reported with the first mismatch. `for_call` makes a resolved `per_1x32` 2-stage plan the call's, from `MoeProblem.call`, as legacy decides on every call: stage 2's reduce mode (`route_reduce`, which also decides the sort's output buffer), the local topk ids, and `sort.quant_a1` in place of `sort` and `quant.a1` where the fused decode sort's gate passes. |
| `dispatch/call_cache.py` | permanent | What v2 decides for a call (the path `route_to_v2` picks, `LocalDispatch`'s dispatch decision), cached per call signature: each entry parameter is keyed by value, by presence, by weight metadata, by bucketed token rows, or not at all (execution only), plus the activation dtype (memoized on its inputs and the variables `resolve_activation_dtype` reads, `ACTIVATION_ENV`), arch, CU count, `AITER_ONLINE_TUNE`, `AITER_MOE_EXPLAIN`, a registered presort, legacy's grouped gfx1250 branch, the gfx942 a8w4 weight relayout tag and `MoeProblem.call` (`local.call_facts`). The environment variables it and `local.call_facts` read are read once (`environment()`; on every call with `AITER_MOEV2_ENV_READ=call`). Cleared, with them, by `tuned.clear_cache()` and `paths.reload()`. `AITER_MOEV2_CALL_CACHE`: unset or `1` on, `0` off, `check` decides every hit afresh too and raises `CallCacheMismatch` on a difference. |
| `dispatch/overrides.py` | permanent | Debug overrides of dispatch decisions (`AITER_BYPASS_TUNE_CONFIG`, `AITER_USE_NT`, `AITER_XBFLOAT16`, `AITER_ONLINE_TUNE`, `AITER_FLYDSL_FORCE`, `AITER_SITUV2_A4W4_FP8_INTER`, ...), read where legacy reads them. |
| `dispatch/profile.py` | permanent | Measured runners-up per tuned key; empty for now. |
| `dispatch/coverage.py` | permanent | Coverage of a taken problem (`classify`: a plan, a gap with no plan from the path's segments, a ranking region naming a legacy branch, a decline caused by the tuned row or by the plan (a 1-stage plan with a SiLU limit), or a resolver raise), whether the exact tuned row runs (`row_status`), and the `reach` rules (`segment_errors`): a "ranked" segment in a ranking entry, a "tuned" or "hibernating" one in none, a "tuned" one run by some shipped tuned row, a "hibernating" one by none. |
| `segments/base.py` | permanent | The `Segment` interface. A segment declares what it can run (`Cap`); anything a problem has that no `Cap` declares rejects the segment. It also declares the buffers it reads (`reads`), and a plan is feasible only if each matches what an earlier segment produced. Optional hooks let it decline an owned tuned row, pick default kernels, rename its stage-2 kernel, set `MOEMetadata` fields and add call arguments to its stage launch (`call_args`). Every segment of a plan `executor.run` runs implements `execute`, its ops on the call; `check_call` raises where legacy raises before it sorts. `reach` says how dispatch gets to the segment without a tuned row: "ranked" (a ranking entry), "tuned" (legacy reaches it only through tuned rows, and a shipped row runs it) or "hibernating" (no shipped row; a GPU test in `tests/moe_dispatch/hibernating.py`). The class docstring documents every attribute and method, grouped by who reads it; the plan-parameter and runtime attributes are declared but not read yet. |
| `segments/stage.py` | permanent | `Stage1` and `Stage2`, the base classes of the stage segments: their `execute` launches the kernel `build` bound with legacy `fused_moe_2stages`' arguments. A `per_1x32` plan takes legacy's MXFP4 branches, where each family adds its kernel's arguments (`stage1_args`, `stage2_args`, each checking it launches that family's kernel) and stage 1 takes both stages' arguments before it launches, as legacy does. `Stage2.launch` is the launch (`comm_fused.stage2_rs` runs the stage 2 it wraps through its runner). |
| `segments/sort.py` | permanent | Token sorting: `moe_sorting` and its helpers, moved from `fused_moe.py`, which imports them (Opus, CK or FlyDSL backend; local topk ids, the adaptive auxiliary sort, FLAT's unsorted input), with the fused decode sort + MXFP4 quant; segment `sort` runs the plain sort through it, segment `sort.aux` the MXFP4 auxiliary sort, segment `sort.flat` the pass-through of the 1-stage FLAT kernels (flat 1 and 2) and segment `sort.quant_a1` the fused decode sort (no path lists it: `resolver.for_call` puts it in a call's plan). Each sort's `execute` then runs legacy's statements up to `fused_moe_2stages` (the route-bucket check, `after_sort`, the output buffer); `call_params` reads the plan parameters `for_call` sets. The legacy gate of the fused decode sort is copied in two parts: what the call's tensors decide (`fused_decode_inputs`) and what the problem and plan decide (`fused_decode_config`). It accepts the FHMoE shared expert and a dedicated table. |
| `segments/quant.py` | permanent | Activation quantization before GEMM1 (with the scale transposed when the stage 1 kernel needs it) and between the GEMMs, including the sorted MXFP4 quant. Both accept the FHMoE shared expert and a dedicated table. |
| `segments/ck.py` | permanent | CK 2-stage GEMM kernels for per-tensor and per-token fp8 and int8, fp8 activations with int4 weights, 1x128 blockscale fp8, fp4 1x32 (declining tuned CK rows on preshuffled MXFP4 weights, which legacy overrides or keeps depending on its default MXFP4 choices) and bf16/fp16 (stage 1 g1u1 only); `ck_moe_stage1` and `_require_shuffled_gfx950_fp8` moved from `fused_moe.py`. |
| `segments/asm.py` | permanent | ASM stage-1 kernels: per-tensor and per-token fp8 and int8 (int8 without `doweight_stage1`), for 1x128 fp8 the kernel that also quantizes the intermediate, writing it and its scales into one buffer (it covers GEMM1 and the intermediate quant); the 1-stage `fmoe` family (`asm.fmoe_1stage`: the legacy default regions and tuned rows, FLAT too). `asm_stage1`, `fused_moe_1stage` and `_retarget_asm_activation` moved from `fused_moe.py`. |
| `segments/ck_tile.py` | permanent | CK-Tile 2-stage kernels on MXFP4 weights: `cktile.gemm1` runs legacy's four CK-Tile branches (as a default or for a `swiglu_mxfp4_bf16_cktile` row), `cktile.gemm2` also the `cktile_*` stage 2 of tuned rows. An alias row is declined where legacy runs other kernels than v2 would: a FlyDSL stage 2 (legacy's tuned FlyDSL branch), a stage 2 that is not CK-Tile (legacy's CK-Tile branches run CK-Tile stage 2), the heuristic FlyDSL branch, past the CK-Tile branches; `tuned_ksplit` reads a row's split-K as legacy does (0 under `AITER_KSPLIT=-1`). After an alias stage 1, `cktile.gemm2` takes the key's stage 2 bias whichever CK-Tile stage 2 the row names (the alias or `cktile_*`), as legacy's CK-Tile branches do. `cktile_moe_stage1/2`, `_is_cktile_mxfp4_stage2_name` and `_cktile_gemm1_k_batch` moved from `fused_moe.py` (which imports them back). |
| `segments/opus.py` | permanent | Opus a8w4 stages, for tuned rows only: `opus.gemm1` (mxfp8 intermediate), `opus.gemm1_layout` (the sorted input of a FlyDSL layout GEMM2) and `opus.gemm2`; `_opus_stage2_fp8_enabled` moved from `fused_moe.py` (which imports it back). |
| `segments/flydsl.py` | permanent | FlyDSL 2-stage stage wrappers, stage-2 route-reduce queries and the MXFP4 reroute and swiglu bias predicates, moved from `fused_moe.py` (which imports them back). Patch `_stage2_scratch` here: `fused_moe.py` holds only an alias. |
| `segments/flydsl_fhmoe.py` | permanent | FHMoE stages (`flydsl_fhmoe.gemm1`, `gemm1_q`, `gemm2`): the FlyDSL MXFP4/MXFP8 kernels through the FHMoE wrappers, the shared expert as the last routed row, its tensors, `swiglu_limit` and `clamp_shared` from the call (`call_args`). The FHMoE contract, metadata and dedicated-table helpers and the two stage wrappers moved from `fhmoe.py` (which imports them back). |
| `segments/mxmoe.py` | permanent | MXMOE (`flydsl_mxmoe_*`) stage wrappers, `_make_mxfp4_metadata`, `_mxmoe_gemm2_sort_block_m` and the inline-sort checks, moved from `fused_moe.py` (which imports them back). |
| `segments/mxfp4.py` | permanent | The `per_1x32` FlyDSL segments for every activation format (fp4, mxfp8, bf16 into fp4 or int4 weights, mxfp8 weights): FlyDSL stage 1 (plain, fused fp4 output, layout-v2 output), FlyDSL and layout-v2 stage 2 (the latter with or without the scatter epilog), MXMOE stages 1 (on activations `quant.a1` quantized, or `gemm1_raw` on the caller's, which it quantizes itself) and 2 (fp4 or mxfp8 activations), the default FlyDSL, a16wi4 and MXMOE SiTUv2 heuristic kernels, and the legacy `get_2stage_cfgs` checks that discard a FlyDSL, Opus or MXMOE tuned row. |
| `segments/whole_graph.py` | to be removed | Whole-graph implementations (`impl__<name>__<config>`) from `aiter.fused_moe_registry`: runs the shipped `impl__flydsl_gfx942__*` rows as legacy does. A whole-graph implementation is opaque to the plan (one segment from the sort to the reduction), so it is not a way to add a kernel: a new kernel is a chain of segments. Deleted with the legacy code, once the FlyDSL gfx942 kernels run as segments. |
| `segments/defaults.py` | permanent | Default kernel parameters (`BLOCK_SIZE_M`, `get_block_size_M`, `get_ksplit`, `use_nt`), moved from `fused_moe.py`; `default_block_m` / `default_ksplit`, the 2-stage defaults of the legacy default branch per quant type. |
| `execute/executor.py` | permanent | Runs a plan on one call. `prologue` is the validation and derived values of the legacy `_fused_moe_impl` up to its dispatch (it normalizes a SiLU `swiglu_limit` as legacy does). `run` walks the plan as legacy runs the rest of `_fused_moe_impl` and `fused_moe_2stages`: the contiguous input, each segment's `check_call`, each segment's `execute` in plan order (the boundary values handed on by `Buf` kind in `Run.values`, the launches held until the run returns, as legacy's locals), then the output contract. The differentials check the path's launches against legacy's (`AITER_MOEV2=off`): the same kernels, arguments and keyword order. |
| `execute/metadata.py` | permanent | `MOEMetadata` and `AsmMoeMode`, moved from `fused_moe.py`. |
| `execute/output.py` | permanent | The caller's `output=` buffer: validation and the final copy, moved from `fused_moe.py`. |
| `migration/__init__.py` | to be removed | The migration paths, one module per path. |
| `migration/local.py` | to be removed | Shared by the single-GPU paths at the `fused_moe_` entry: the common claims checks (`why_not` gives each refusal's reason; per-path allowances: activations, gate modes, bias, activation parameters, padding, `quant_dtype_a`, g1u0; calls legacy rejects with the a16w4 `NotImplementedError` are declined), the per-key cached resolve, the log-only second lookup after the sort (2-stage plans only, as in legacy; a call where it would raise or be declined is declined), the MXFP4 second resolutions of `_fused_moe_impl` (an MXMOE row the caller's `block_size_M` overrides, a tuned inline-sort row the call cannot run; a call whose fallback key v2 declines is declined before anything is logged, and the inline-sort check, which probes a JIT module, runs only after the first lookup has logged, as in legacy), the run and `dispatch_record`. `run` splits into `_decide` (cached per call signature, `dispatch/call_cache.py`) and `_execute`, the per-call steps (prologue, fallback warnings, block-size checks, the call's plan from `resolver.for_call`, kept in the decision, and the launch) that a cached and a fresh decision share. With `fhmoe=True` the key carries the shared expert and the selected block size is enforced; a lookup with no call (the FHMoE capability probes) skips the second-lookup decline. `takes` uses `key_args_supported`, the key-level counterpart of the claims checks (arches, shared expert, dedicated tuned table, scatter, bias and padding allowances, MXMOE exclusion only for per_1x32). With `fhmoe=True`, `_check_fhmoe` applies legacy's `_use_fhmoe_wrappers` consistency check (stage tiles against `block_m`) to the lookups legacy checks: the first and each MXFP4 fallback (legacy discards the lookup after the sort unchecked). Every path declines while a presort is registered (`presort_registered`: legacy consumes it), and `legacy_grouped_gfx1250` names the calls legacy's grouped gfx1250 branch takes. |
| `migration/a8w8_pt.py` | to be removed | Path `a8w8_pt` (per-tensor fp8 and int8 weights): its claims, segments, `takes` and registration. |
| `migration/a16w16.py` | to be removed | Path `a16w16` (unquantized bf16/fp16, `QuantType.No`): its claims, segments, `takes` and registration. |
| `migration/a8w8_ptok.py` | to be removed | Path `a8w8_ptok` (per-token fp8 and int8 weights, and int4 weights packed in `uint32` with fp8 activations): its claims, segments, `takes` and registration. |
| `migration/a8w8_blockscale.py` | to be removed | Path `a8w8_blockscale` (fp8, 1x128 activations and 128x128 weight blocks; `per_128x128` calls too, which legacy remaps): its claims, segments, `takes` and registration. |
| `migration/a4w4.py` | to be removed | Path `a4w4` (MXFP4 activations and weights, `per_1x32`, gfx950; Silu, Gelu, Swiglu, SiTUv2, bias, activation parameters, padding): its claims, segments, `takes` and registration. Calls with `num_local_tokens`, `a1_scale` or activation scales find no 2-stage plan: only a tuned 1-stage row runs them, and the rest are declined. |
| `migration/a16w4.py` | to be removed | Path `a16w4` (bf16 activations into MXFP4 weights, gfx942 and gfx950): its claims, segments, `takes` and registration. |
| `migration/a16wi4.py` | to be removed | Path `a16wi4` (bf16 activations into int4 weights in 1x32 groups, gfx942 and gfx950): its claims, segments, `takes` and registration. |
| `migration/a8w4.py` | to be removed | Path `a8w4` (mxfp8 activations into MXFP4 weights, gfx950): its claims, segments, `takes` and registration. |
| `migration/mxfp8.py` | to be removed | Path `mxfp8` (mxfp8 activations and weights, gfx950): its claims, segments, `takes` and registration. |
| `migration/fhmoe.py` | to be removed | Path `fhmoe` (entry `fhmoe`, gfx950): FHMoE calls (shared-expert tensors, the shared expert as the last routed row; MXFP4 or MXFP8 routed weights). `run` follows `fhmoe_`: the contract checks, the activation format from the gate layout, the `clamp_shared` check and the DSV4 I384 or MXFP8 dedicated table, then the local dispatch. Also the capability checks `supports_dsv4_i384_fhmoe` and `supports_mxfp8_fhmoe_config`, resolved through the path (each probe key's metadata gets legacy's stage-tile consistency check). A call with `a1_scale`, `a2_scale` or `num_local_tokens` (key features the FHMoE segments do not declare) or with `doweight_stage1` is not claimed (`why_not`), so v2's probes, which log, do not run for it. Interleaved MXFP4 calls legacy's grouped gfx1250 branch takes stay on legacy. |
| `tuning/__init__.py` | permanent | Empty subpackage; a later step adds the tuner. |

## Tests

| File | Lifetime | Purpose |
|---|---|---|
| `tests/test_moev2_imports.py` | permanent | `aiter/moev2` imports no legacy MoE module. |
| `tests/test_moev2_switch.py` | to be removed | `AITER_MOEV2` parsing and routing; the v2 entry point keeps the legacy signature; v2 runs see the legacy fused decode sort switch. |
| `tests/test_moev2_hooks.py` | permanent | The hooks restore the previous state. |
| `tests/test_moev2_differential.py` | to be removed | Runs the differential harness: dispatch on the CPU, outputs on the GPU (with `AITER_MOEV2_GPU_DIFFERENTIAL=1`; CI runs the rest). |
| `tests/test_moev2_dispatch.py` | permanent; the tests against legacy are removed | Unit tests of the problem, plans, capabilities and segment boundaries, kernel names, resolver and overrides, the executor (including the packed 1x128 stage 1 buffer), and the local paths (claims, `takes`, g1u0 outside the 1-stage keys left to legacy, the second-lookup declines, the 1-stage ASM defaults and tuned rows (FLAT, the twin-activation retarget, the declines), the 1x128 block_m and split-K defaults, the int8 and int4 weight defaults, the a4w4 defaults, row discards and MXFP4 fallbacks, the a16w4, a16wi4, a8w4 and mxfp8 defaults and tuned rows, the CK-Tile alias and stage-2 rows, the 1-stage SiTUv2 ASM row discard, the prologue's `swiglu_limit`, the FHMoE helpers, stages, capability checks, API errors and declines, `graduated_claims`); the snapshot's feature variants are valid legacy calls. |
| `tests/test_moev2_ranking.py` | permanent | Unit tests of the ranking table and its checks, including predicates, their evaluation order, legacy regions and untuned-only regions. |
| `tests/test_moev2_coverage.py` | permanent | Unit tests of the coverage classification (including a resolver raise) and checks, `takes` rejecting what `why_not` refuses, the known-declines list, and the coverage report on every arch. |
| `tests/test_moe_dispatch_snapshot.py` | permanent | Legacy dispatch matches the golden snapshot. |
| `tests/moe_dispatch/keys.py` | permanent; the feature variants are removed | Dispatch keys per simulated arch: every tuned row plus a grid of untuned keys. For the quant types v2 paths take (`FEATURE_QUANT_TYPES`), feature variants: the same call with one more `get_2stage_cfgs` feature (`num_local_tokens`, activation scales, bias, padding, ...), so the snapshot names the key whose decision changed. The `per_1x32` grid also runs on `MXFP4_SHAPES` and in the `MXFP4_VARIANTS` (bias, gate/up interleaved, tagged separated, padding). FHMoE keys: every dedicated-table row, and per geometry a token count without a row. |
| `tests/moe_dispatch/arch_sim.py` | permanent | Runs dispatch as if on a given GPU arch, in a process without a GPU. |
| `tests/moe_dispatch/snapshot.py`, `record.py` | permanent | Generate, check or update the legacy dispatch snapshot (`golden/*.jsonl.gz`), read from frozen tuned tables (`golden/inputs/`). |
| `tests/moe_dispatch/differential.py` | to be removed | Requires v2 to make the same dispatch choice as legacy for every key a path claims, and counts the keys a path hands back to legacy as 1-stage or as a named legacy 2-stage branch (whose stage 1 the legacy record must run). `--env NAME=VALUE` compares with live legacy records under a dispatch override. Paths of the `fhmoe` entry see every key with the shared expert added and are compared with live `fhmoe_` dispatch (claimed, declined where legacy raises, declined where legacy runs). Every decline of a key legacy runs, hand-backs included, fails unless `known_declines.py` lists it; the report prints the count per entry. A taken key declined only by the lookup after the sort counts as a decline with that lookup's reason. Under `AITER_BYPASS_TUNE_CONFIG` a 1-stage row v2 does not run is an ordinary decline (legacy runs no tuned row). |
| `tests/moe_dispatch/coverage_checks.py` | permanent | The coverage report over the snapshot keys of every arch: the matrix per path, split by whether legacy runs the key; fails on a raise, or on a gap `known_declines.py` does not list, where legacy runs the key, and on `segment_errors` (the shipped-row rules only when every arch runs), and on a `hibernating.py` entry whose test is missing; lists the tuned rows that do not run and the segments by reach. Run by `tests/test_moev2_coverage.py`. |
| `tests/moe_dispatch/hibernating.py` | permanent | The GPU test of each hibernating segment; empty (no segment hibernates). |
| `tests/moe_dispatch/known_declines.py` | to be removed | The declines v2 keeps where legacy runs the key (for the differential and the coverage report), each with its paths, decline reason (a regular expression), problems and todo: legacy bugs v2 does not reproduce (g1u0 on CK, padding on kernels without it, 1-stage rows for bias/padding/exclude_mxmoe/Gelu calls, interleaved fp4 FlyDSL, CK-Tile alias rows outside the CK-Tile branches, a 1-stage plan with a finite SiLU limit), parts not ported (CK a16w4, SiTUv2 on CK-Tile/CK, the MXMOE fallback a bypassed row turns off, Opus padding, MXMOE a8w4 with Opus, post-reduction rows, MXFP4 activation scales and `num_local_tokens`, a16wi4 `doweight_stage1`), and FHMoE rows without a segment. |
| `tests/moe_dispatch/key_checks.py` | to be removed | Per key: the problem/legacy key round trip, and the tuned lookup returns legacy's row. |
| `tests/moe_dispatch/ranking_checks.py` | permanent | Every rankable snapshot key, and the same key with the shared expert added, lands in one ranking entry and region, and every region is reached. |
| `tests/moe_dispatch/gpu_differential.py` | to be removed | On a GPU, a path launches the same kernels on the same inputs as legacy and gives the same output (`--path`; `--synth-table` adds tuned rows the shipped tables lack). The cases cover every weight format a path takes, with bias, `swiglu_limit`, gate/up layouts and environment overrides; the FHMoE cases are built as `op_tests/test_fhmoe.py` builds them. Sorted buffers and MX scales are compared only where the kernels write them; a JIT build that fails is compared by its module; an out-of-memory case is skipped, and a skipped case fails the run. |
| `tests/moe_dispatch/inventory.py` | to be removed | Every name used from the legacy MoE modules, and every monkeypatch of them. |
| `tests/moe_dispatch/gpu_suites.py` | to be removed | The GPU test suites each path must pass with `AITER_MOEV2=<path>`; `--compare` runs each with `off` and with the path and fails where v2 fails and legacy passes, for a path that is not implemented, or when no suite runs on the arch. |
| `tests/moe_dispatch/perf_baseline.py` | permanent | End-to-end MoE performance baseline (`golden/perf_gfx950.json`). |
