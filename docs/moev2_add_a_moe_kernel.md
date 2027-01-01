# How to add a new MoE kernel to AITER (moev2)

This tutorial is for kernel authors who want a new MoE kernel to run through the moev2
dispatch (`aiter/moev2`). It covers the three kinds of change, from smallest to largest:

| You are adding | Typical v2 work |
|---|---|
| A new **instance** of a family v2 already runs (a CK tile, a FlyDSL tile, an ASM kernel in `hsa/<arch>`) | Usually none: add it to the family's instance list, tune, ship the rows |
| A new **capability** of an existing kernel (an activation, a dtype, a feature) | Widen the segment's `Cap`s |
| A new **kernel family** (a new stage 1, stage 2, a fused multi-op kernel; not a whole-graph implementation, section 6.3) | A new segment, its kernel-name grammar, tests; this is most of the tutorial |

Read "The transition rule" first: it decides where your kernel has to land. Section 3
follows one `fused_moe` call through dispatch and execution, step by step.

This tutorial follows the code of this PR, which includes phase 5: the v2 tuner and its
plan files, users' v2 tuned tables (`AITER_MOEV2_TUNED_TABLE`), the converted tables
under `aiter/configs/moev2/`, `param_space` and `default_params`, `reads_with`, the
checks and flags derived from the boundaries once the kernels are chosen
(`plan_mismatch`, `boundary_flags`), the structured `Buf` fields, the ranking refit
report and the phase-5 CPU gates. A few parts describe what comes later, and each is
marked **not in this PR yet**: `AITER_MOE_FORCE`, the outcome counter
(`aiter.moev2.paths.outcomes`), the cross-checkout runner, the GPU differential's
shipped-row cases (`--model-table`), and the fail-closed and online-tuning steps of
resolve (3.6). Read those parts as where the design goes; the rest is what this PR runs.

---

## 1. The transition rule (read this first)

No moev2 path has graduated. With `AITER_MOEV2` unset, the default, every call still
runs the legacy code in `aiter/fused_moe.py` and `aiter/fhmoe.py`. v2 runs a call only
when you enable its path explicitly, for example `AITER_MOEV2=a8w4`, or
`AITER_MOEV2=a8w4,a4w4`, or `on`. It is read once per process; tests that change it call
`aiter.moev2.envs.reload()`.

So until the legacy code is retired, two dispatchers exist. That has consequences for a
new kernel:

- **Kernel wrappers are shared.** Put the Python wrapper of your kernel under
  `aiter/ops/...` (or in a `aiter/moev2/segments/*.py` module that legacy imports back,
  as `segments/opus.py` does for `_opus_stage2_fp8_enabled`). There must be one copy.
- **Shipped tuned rows are read by both sides.** The shipped tables
  (`aiter/configs/tuned_fmoe.csv`, `aiter/configs/model_configs/*tuned_fmoe*.csv`,
  `tuned_fhmoe.csv`) are legacy's, and v2 reads a converted copy of them under
  `aiter/configs/moev2/`, which must equal a fresh conversion
  (`tests/moe_dispatch/convert_tables.py --check`; on a stale copy a call v2 would
  serve raises, naming the files, and the pre-checks workflow fails,
  `aiter/moev2/dispatch/table_sources.py`). No CI workflow regenerates it: run
  `convert_tables.py --update` yourself. You cannot ship a row only to v2.
- **A row naming a family legacy does not know is a bug for default users.** Legacy
  classifies kernel names with its own `startswith` checks. An unknown stage-1 name goes
  to its ASM branch (`asm_stage1`). An unknown stage-2 name goes to
  `aiter.ck_moe_stage2_fwd`, where CK logs "ck kernel not found" and runs its heuristic
  instance, so another kernel runs silently.
  So:
  - **Existing family:** ship rows as today.
  - **New family, and default users should get it:** add the legacy branch too (in
    `get_2stage_cfgs` in `aiter/fused_moe.py`, calling the shared wrapper), ship the
    rows, and keep both sides equal. The CPU and GPU differentials fail when they
    diverge.
  - **New family, v2 only:** ship no row naming it. Users opt in with the path switch
    plus their own v2 tuned table, written by the v2 tuner; otherwise such a segment is
    reached only by its tests:

    ```bash
    AITER_MOEV2=a16w16 \
    AITER_MOEV2_TUNED_TABLE=/path/to/my_plans.csv \
    AITER_MOEV2_TUNED_TABLE_MODE=override \
    python my_model.py
    ```

    `my_plans.csv` is a v2 plan file written by the v2 tuner (section 7). The segment's
    `reach` is then `"hibernating"`, and it needs a GPU test (section 6.6).
- **No behavior change for existing keys.** While v2 is being brought to parity with
  legacy (the migration), a new segment may not change what any key legacy serves runs.
  The CPU differential (`differential.py --check`), which compares v2's plan of every
  grid key with legacy's recorded decision, must stay clean. In practice, a new segment
  is reached through tuned rows, not through the default ranking (6.5).
- **`aiter.moev2` imports on CPU, without legacy.** No `aiter/moev2` module may import
  `aiter.fused_moe`, `aiter.fhmoe` or `aiter.fused_moe_bf16_asm`, and every module must
  import on a machine without a GPU (`tests/test_moev2_imports.py`). So the wrapper
  module your segment imports, and the instance list behind its `param_space`, must be
  plain Python at import time: load compiled modules inside the functions that launch.
  `build_checks.py` calls `param_space` on CPU.

---

## 2. Five concepts

Everything below uses these. The reference for every attribute and method is the
docstring of `Segment` in `aiter/moev2/segments/base.py`.

**The problem.** `MoeProblem` (`aiter/moev2/problem.py`) is what dispatch decides on:
shape (`m`, `model_dim`, `inter_dim`, `experts`, `topk`), arch and CU count, `act_in` /
`w1` / `w2` as `ScaleSpec`s (dtype, quant group, scale dtype), `out_dtype`, activation,
layout (gate mode, shuffle, g1u1, padding), `features` (`doweight_stage1`, `ep_mask`,
`bias1`, ...), `extras` (`block_size_M`, ...) and the call facts `call`
(`unsorted_routes`, ...). These are four kinds of field (key fields, features, extras,
call facts), and a segment matches each kind differently; the `MoeProblem` docstring
defines them and says how to choose the kind of something new.

**The op chain.** Every plan covers the ops of `aiter/moev2/dispatch/ops.py` in order:

```text
SORT, QUANT_A1, GEMM1, ACT, QUANT_INTER, GEMM2, REDUCE   (+ COMM_IN/COMM_OUT, TAIL)
```

**Segments.** A segment is a thin adapter over one kernel family that covers a span of
the chain (`covers = (first, last)`). For example `ck.gemm1` covers `(GEMM1, ACT)`,
`ck.gemm2` covers `(GEMM2, REDUCE)`, the 1-stage ASM kernel covers `(QUANT_A1, REDUCE)`,
and a whole-graph implementation covers `(SORT, REDUCE)`. A plan is a chain of segments
whose spans are adjacent, and whose boundary formats match: each segment declares the
`Buf`s it `reads`, the `Buf` it `produces` (its primary output) and its
`side_outputs` (`aiter/moev2/dispatch/buf.py`). The segment does not choose these: what
each op of the chain reads and writes fixes them. The `dispatch/ops.py` docstring
defines the primary output, side outputs, internal outputs and reads, with examples.

**Paths.** A path (`aiter/moev2/migration/<path>.py`) claims a family of calls (for
example `a16w16`: bf16/fp16, unquantized) and lists the segments it may combine
(`SEGMENTS`). `AITER_MOEV2=<path>` switches it on.

**How a plan is chosen.** The resolver (`aiter/moev2/dispatch/resolver.py`):

1. finds the feasible structures: segment chains that cover the op chain, whose
   `Cap`s accept the problem and whose boundaries match (`feasible_plans`);
2. if a tuned table has a row for the key, runs it. A shipped row (the converted legacy
   tables) runs the structure whose segments own its kernel names (`owns`, `check_row`,
   `row_params`), falling back to a smaller token tier as legacy does. A row of a v2
   plan file (the tuner's output, section 7) names its structure and each segment's
   candidate; it matches its exact key only, is built by `resolver.build`, and is
   refused unless each candidate is in that segment's `param_space(p)`;
3. otherwise consults the default ranking (`aiter/moev2/dispatch/ranking_table.py`) and
   runs the first feasible structure it lists, each segment at its `default_params`:
   the kernels legacy's default branch names, at its default block size, split-K and
   non-temporal loads.

The tuner (`python -m aiter.moev2.tuning`, section 7) enumerates the same structures
and, per segment, the candidates of `param_space(p)`, and measures them end to end. A
new segment with a `param_space` is tuned with no tuner change.

To see all of this, set `AITER_MOE_EXPLAIN=1`: for each new problem (resolutions are
cached, so a repeated problem logs once), the log lists the problem, the feasible
structures, each rejected segment with the reason, and the choice. Section 3 goes
through each of these steps in detail.

---

## 3. How a `fused_moe` call is handled

This section follows one call from the public API to the kernel launches. It describes
the design's end state: every path has graduated, the legacy bodies are deleted, and
`aiter/fused_moe.py` and `aiter/fhmoe.py` are thin re-export shims over `aiter.moev2`
that keep the public import paths and op schemas. The functions named are today's where
they exist. The per-call steps that `LocalDispatch` (`aiter/moev2/migration/local.py`)
runs today (key from the call, per-key cache, the lookup after the sort, the executor
call) move into `aiter/moev2/api.py`. What is different while legacy still runs is in
3.9; the examples are real `AITER_MOE_EXPLAIN=1` output of today's code on a simulated
gfx942 with 80 CUs (MI308X). Section 3.10 follows one real call on a gfx950 GPU through
every step.

### 3.1 The whole flow

```text
fused_moe(hidden_states, w1, w2, topk_weight, topk_ids, ...)
  1. prologue   validate the inputs; derive M, topk, E, model_dim, inter_dim, g1u1
  2. problem    MoeProblem: the dispatch key (M as its bucket, formats, layout, features)
  3. cache      one Resolution per MoeProblem; a hit skips step 4, and its log lines
  4. resolve    a. feasible structures   segments whose Caps accept the problem, chained
                                         by their Buf boundaries
                b. debug overrides
                c. tuned table           the tuner's plans, then a legacy-format row
                d. online tuning         opt-in
                e. default ranking       one entry, one region, its first feasible structure
                f. lower the plan        each segment's params, checks, MOEMetadata
  5. execute    sort, quant A1, stage 1, quant inter, stage 2, output
```

Steps 1 to 3 run on every call, step 4 once per distinct problem, step 5 launches the
kernels.

### 3.2 Entry points

- **`fused_moe(...)`**, functional and stateless, with the legacy signature: steps 1 to 5
  on every call.
- **The torch ops `fused_moe_` and `fhmoe_`** keep their names and schemas, so graph
  capture and `torch.compile` see the same ops; their bodies run the same steps.
  `fhmoe_` puts the shared expert in the problem (`SharedExpertSpec("fused_row", E - 1,
  ...)`: the last routed row computes it) and reads a dedicated table (3.6c).
- **`MoeEngine`** (`aiter/moev2/engine.py`), stateful, one per geometry and shared by
  the layers of a model: `prepare()` runs step 4 once per token bucket (`graph_capture`
  set on the buckets that will be captured, so segments that cannot be captured are not
  feasible there) and checks that every rank resolved the same plans. `forward()` runs
  step 5 only. Plans that communicate (EP, TP) exist only here: the functional entry
  points never see a `ParallelSpec`.

### 3.3 Step 1: the prologue

`executor.prologue(call, quant_remap)` does what the legacy `_fused_moe_impl` does before
it dispatches, and raises before any dispatch on a bad call:

- `M, topk = topk_ids.shape`; `E, model_dim, inter_dim = get_inter_dim(w1.shape,
  w2.shape)`; g1u1 when `w1` holds gate and up (`w1.shape[1] == 2 * inter_dim`); the
  global expert count from `expert_mask` under EP;
- checks: the weight shapes, an fp16 or bf16 output dtype, and the caller's `output`
  buffer (shape, dtype, device, no overlap with `hidden_states`);
- `quant_remap` maps a quant type to the one that runs it.

### 3.4 Step 2: the problem

`api.dispatch_key(c)` and `api.problem_from_key` (together, `api.build_problem`) build
the `MoeProblem` of section 2. Four of its fields are decided here, not by the caller:

- **M is the bucket.** `get_padded_M(M)`: the next power of two below 32768, then 32768
  for 32768 to 131071, then 131072. Every token count in a bucket gets the same plan,
  and the tuned table keys on the bucket.
- **The activation format** `act_in` comes from `policy.resolve_activation_dtype` (quant
  type, weight dtype, activation, gate mode, M, arch, whether `a1_scale` is given),
  unless the call passes `quant_dtype_a`. It can change inside a bucket: on gfx950,
  MXFP4 SwiGLU takes bf16 activations below 256 tokens and fp4 from 256. Since `act_in`
  is part of the problem, the two halves of bucket 256 are two problems with their own
  plans.
- **Features come from the inputs**, never from a flag the caller sets: `bias1` given
  adds `"bias1"`, `expert_mask` adds `"ep_mask"`, `a1_scale` or `a2_scale` adds
  `"act_scales"`, and so on for `bias2`, `doweight_stage1`, `num_local_tokens` and
  `scatter`. A segment that does not list a feature rejects the problem (section 2:
  `Cap.features`), so an input can never reach a kernel that would ignore it.
- **The arch and CU count** are the running GPU's (`get_gfx_runtime()`, `get_cu_num()`),
  not the build's target list. The weight layout comes from the tensors' tags
  (`is_shuffled`, `gate_up_interleave`).

Two more kinds of field come from the call (the `MoeProblem` docstring defines both):
the **extras**, from legacy's remaining key arguments (a caller's `block_size_M`, a
dedicated table), and the **call facts** (`local.call_facts`), from the call's tensors
and the environment, which are not in the key. The resolution that logs (and that
legacy's lines are compared with) is of the problem without facts; the plan a call runs
is of the problem with the facts its path's segments name (`LocalDispatch.call_plan`).

`AITER_MOE_EXPLAIN=1` prints the problem first:

```text
[aiter.moe] problem: gfx942 M=1(bucket 1) H=2048 I=192 E=128 k=8
            act_in=bfloat16/none w=bfloat16/none silu separated shuffled
            features=doweight_stage1
```

### 3.5 Step 3: the cache

The `Resolution` of each problem is cached (`tuned.cached`); `tuned.clear_cache()` clears
every v2 dispatch cache, the default-parameter helpers of `segments/defaults.py`
included. As with the legacy `get_2stage_cfgs` cache, a problem's log lines and its
explain lines are emitted once, when it is resolved: a repeated problem logs nothing.
A test or tool that changes an override variable, the tuned table or the simulated arch
calls `clear_cache()` before the next call.

### 3.6 Step 4: resolve

`resolver.resolve(problem, segments)` returns a `Resolution`: the plan, the plan lowered
to `MOEMetadata` (the stage callables and flags the executor reads), the log lines in
legacy's order, and the explain lines. At the end state `segments` is every registered
segment. In outline:

```python
def resolve(p):
    plans = feasible_plans(p)                                   # a
    if not plans:
        raise NoImplementation(p, why=rejected)
    if (o := overrides.lookup()) and (plan := forced(p, plans, o)).ok:  # b
        return plan                                             #   source="override"
    found = tuned_table.lookup(p)                               # c
    for structure, candidates in found.tuner:                   #   the tuner's plans
        if (plan := build(p, structure, candidates)).ok:
            return plan                                         #   source="tuned"
    if found.cells and (structure := match_row(plans, found.cells)) and not rejected_row:
        return lower(structure, found.cells)                    #   source="tuned"
    if online.enabled(p) and (row := online.tune(p, plans)):    # d
        return lower(match_row(plans, row), row)                #   source="online"
    if ranking.requires_tuned(p):
        raise NotTuned(p)                                       #   fail closed
    region, structure = ranking.best(p, plans)                  # e
    return lower(structure, default_params(p, structure))       # f, source="default"
```

`NoImplementation`, `NotTuned`, `ranking.requires_tuned` and `online` do not exist yet
(3.9 says what happens instead today). Nor, in this PR, does the debug override
`AITER_MOE_FORCE` (b).

#### a. Feasible structures

`feasible_plans(problem, segments)` returns the structures that can compute the problem,
and why each other segment cannot:

1. Each segment's `reject_reason(problem)` checks its `Cap`s (section 2), call facts
   included. A segment with a reason is out, and the reason is reported.
2. The op chain of the problem (`ops.chain`: `SORT .. REDUCE` for local MoE, plus
   `COMM_IN`/`COMM_OUT` with a `ParallelSpec` and `TAIL` with a tail) is walked from
   the first op. At each op it tries every remaining segment that starts there, and
   keeps it when every `Buf` it `reads` matches the newest `Buf` of that kind handed on
   before it, as a primary or a side output: the routing buffer both GEMMs read comes
   from the segment that sorted (the sort, or a fused segment that hands the routing on
   as a side output), not from the segment just before. A segment that fits the chain
   but sits in no plan because of a boundary is reported with the first mismatch.
3. No kernel is chosen yet, so a format that depends on the kernel reads as "any" here.
   Step f checks the boundaries again once the kernels are chosen.

There are few segments per span, so there are dozens of structures at most. For a bf16
call on gfx942:

```text
[aiter.moe] feasible structures (4):
[aiter.moe]    S1 sort | quant.a1 | ck.gemm1 | quant.inter | ck.gemm2
[aiter.moe]    S2 flydsl942.sort | flydsl942.gemm1 | flydsl942.gemm2 | flydsl942.reduce
[aiter.moe]    S3 flydsl942.sort | flydsl942.gemm1 | flydsl942.gemm2_atomic
[aiter.moe]    S4 flydsl942.sort_decode | flydsl942.gemm1_decode | flydsl942.gemm2_decode
[aiter.moe] rejected: asm.fmoe_1stage (act_in bfloat16/none not in {float8_e4m3fnuz/1x128};
            act_in bfloat16/none not in {float8_e4m3fnuz/per_token}; ...; arch gfx942 not in {gfx950})
```

`asm.fmoe_1stage` has one `Cap` per format it runs, and the reason lists why each one
fails. `S2` to `S4` (the gfx942 FlyDSL pipelines) are feasible but not picked by the
ranking here: it ranks them only for the clamps their kernels apply and CK's do not
(`flydsl_gfx942.flydsl_clamps_by_default`, `flydsl_gfx942.flydsl_applies_swiglu`), and
`S3` has `reach = "tuned"`, so only a tuned row naming its kernels runs it.

#### b. Debug overrides

Two variables, both read in `dispatch/overrides.py`, change the choice for every call.
They are for debugging and comparisons, not for deployment:

- **`AITER_MOE_FORCE`** (not in this PR yet) forces a plan, or part of one. It
  is a comma-separated list. A segment name (`flydsl.gemm2`) requires the structure to
  contain that segment; `<segment>.<param>=<value>` (`ck.gemm1.block_m=32`,
  `ck.gemm1.kernel=<name>`) also fixes one of its params. Values are ints,
  `true`/`false`, or strings (kernel names); a malformed list raises.
  `overrides.lookup()` returns the parsed list, and `resolver.pick` turns it into a
  structure and params:
  - **The structure**: of the feasible structures that contain every named segment, the
    one the default ranking (step e) picks, else the first. So naming a segment the
    ranking does not pick (a `reach = "tuned"` variant such as `flydsl942.gemm2_atomic`)
    selects a structure with it.
  - **Each segment's params**: the forced ones, then those every `param_space(p)`
    candidate with the forced values agrees on (a forced kernel brings its `block_m`),
    then its `default_params`. Each forced value must be some candidate's: forcing
    is limited to what the tuner may choose. A segment without `default_params` needs
    its kernel forced, and a segment with no params (`sort`, the quant segments) can
    only be named.
  - **Shared values**: `block_m`, `nt` and the other values besides the kernel are the
    plan's, as a tuned row's columns are, so a forced stage 2 kernel sets the stage 1's
    `block_m` too; two segments implying two values of one is an error. A kernel
    run with other params than its segment's defaults must be a candidate with them
    (`params_reason`): a default FlyDSL kernel keeps its own `block_m`, so forcing
    another refuses rather than running it at the wrong one.

  The plan is then lowered as a default plan is (step f, with its `plan_mismatch`
  check and the stage 2 rename `stage2_kernel`; a whole graph as its tuned row is),
  and every forced value must survive lowering. Where any of this fails, the problem
  resolves as if the variable were unset, and `[fused_moe] AITER_MOE_FORCE not applied
  for <key>: <reason>` is logged once per problem. Otherwise the log says
  `[fused_moe] AITER_MOE_FORCE: using <plan>`, and the explain output `override:
  selected <plan>`. A problem with a dedicated table (FHMoE) or a comm_fused row's
  cells is never forced, and the list is not even parsed for it: its caller built
  around that plan. The tuner's default plans (`resolver.default_plan`, `build`)
  ignore it; the tuner's "current plan" (`resolve`) does not.
- **`AITER_BYPASS_TUNE_CONFIG=1`** skips the tuned table (step c), so the ranking
  decides.

Under either, the plan's source is `"override"`. Nothing is specific to a kernel: a new
segment can be forced as soon as it is in a path, and a backend choice worth forcing is
a segment of its own, so it has a name. To pin a plan for one key only, use a tuned row
in your own plan file instead (step c, `AITER_MOEV2_TUNED_TABLE_MODE=override`).
Legacy's one-off variables are read only during the migration (section 3.9).

#### c. Tuned table

`tuned_table.lookup(problem)` reads one table assembled from:

- **the shipped tables**: legacy's tuned CSVs, the files legacy reads, converted to v2
  plan files under `aiter/configs/moev2/` (`convert_tables.py --update`), one per legacy
  file; `sources.csv` there records each source file's sha256, and while a converted
  copy v2 would read is stale (`tuned_table.stale`: a legacy file changed, added or
  removed) a call that reads it raises, naming the files, so the two can never
  disagree; the main and FHMoE tables are checked unless the mode is `replace`, the
  stage-2 FP8 tables only while AITER_FLYDSL_STAGE2_FP8=1 or
  AITER_MXFP4_INTERMEDIATE=1, the swiglu_limit tables only for a call that reads them;
- **the swiglu_limit tables**, for a SiLU call clamped on per-tensor, per-token or
  1x128 fp8 (`tuned_table.limit_tag`): legacy's rows tuned at one limit (`_tag`
  `swiglu_limit=<limit>`), one table per limit, read before the main table by
  `tuned_table.limit_lookup` whatever the user's tables are, as legacy reads them
  apart; a row whose kernels cannot apply the clamp is discarded with a warning. The
  MoE tuner writes them under `--swiglu_limit`;
- **the power tables**, under AITER_SELECT=power: legacy's power tables
  (`aiter/configs/power_configs/`) converted for this machine to
  `power_configs/moev2/<gfx>_cu<cu_num>/` (`python -m aiter.moev2.dispatch.power`,
  which each machine runs for its own rows, and the MoE tuner
  runs after a `--select power` tune), laid over the shipped tables as legacy lays them:
  a power row replaces the shipped rows of its shape, and of its `_tag` when the power
  file has that column (blank, `0` and `0.0` all mean no tag). A missing or stale copy
  raises, as a stale shipped copy does;
- **the user's tables**: `AITER_MOEV2_TUNED_TABLE` (one or more files, plan files or
  legacy CSVs) with the required `AITER_MOEV2_TUNED_TABLE_MODE`: `replace` (the shipped
  tables are not read), `override` (one table in which the user's row of a key wins:
  each step of the lookup, exact key, then the activation-agnostic row, then smaller
  token tiers, asks the user's tables first, so a shipped exact row still beats a user's
  fallback) or `extend` (one table; a key in both raises).

The key columns are `cu_num`, `token` (the bucket), `model_dim`, `inter_dim`, `expert`,
`topk`, `act_type`, `dtype`, `q_dtype_a`, `q_dtype_w`, `q_type`, `use_g1u1` and
`doweight_stage1`; a dedicated table (FHMoE) adds `shared_expert_id`, `hidden_pad`,
`intermediate_pad` and `gate_mode`, and a TP row tuned with its collective
adds `tp`, `comm`, `add_shared` and `gpu_model`. A key has two kinds of row, tried in
this order:

1. **The tuner's plans** (section 7): a structure (segment names) and each tunable
   segment's candidate (`kernel`, `block_m`, `ksplit`, `nt`, `xbf16`, `flat`). They
   match the exact key only. `resolver.build` uses one when the structure is feasible
   for this problem and each candidate is in its segment's `param_space(p)`; otherwise
   it logs `[fused_moe] moev2 tuned plan <structure> for <key> not used: <reason>` and
   tries the next.
2. **A legacy-format row** (`kernelName1`, `kernelName2`, `block_m`, `ksplit`,
   `run_1stage`, `nt`, `xbf16`, `flat`), with legacy's fallbacks: the exact key, then
   the activation-agnostic row (rows of other families than CK 2-stage and MXFP4), then,
   for the 131072 bucket, the 32768 one. A dedicated table matches its exact key only.
   A 1-stage row whose activation the ASM 1-stage kernels lack is discarded first, with
   `discarding 1-stage tuned config for unsupported activation ...; using default
   heuristics`. The row then goes through:
   - **`match_row(plans, row)`**: `kernel_names.parse` classifies each name, and the row
     runs the feasible structure whose GEMM1 segment `owns` `kernelName1` and whose
     GEMM2 segment owns `kernelName2` (a 1-stage row: the 1-stage segment). A name
     no segment owns is
     an error at the end state. A segment's `fits_row` can leave the row to another
     structure. Where several structures run the row, the one with the fewest segments
     wins: a row naming a fused kernel asks for the fused path, and its unfused fallback
     runs the row where the call cannot run the fused one (for example
     `mxmoe.gemm1_unsorted`, which needs the call fact `unsorted_routes`, else `sort.aux`
     then `mxmoe.gemm1_raw`).
   - **`check_row`** on each segment of that structure: a row the segment cannot run is
     discarded with legacy's warning (for example `Acme stage 2 needs model_dim % 256 ==
     0; using default heuristics` in section 6.3), and the default ranking (e) picks
     the plan as if no row existed.
   - **`row_params`** on each segment: what the row sets besides the kernel names
     (`block_m`, `ksplit`, ...). `AITER_USE_NT` and `AITER_KSPLIT` apply on top.

A tuned bf16 key:

```text
[aiter.moe] tuned lookup: kernelName1='moe_ck2stages_gemm1_256x32x64x64_1x4_TypeCastExpertWeight_v1_...'
[aiter.moe] selected sort | quant.a1 | ck.gemm1(kernel=moe_ck2stages_gemm1_..., kernel2=moe_ck2stages_gemm2_...,
            ksplit=0, nt=False) | quant.inter | ck.gemm2(kernel=moe_ck2stages_gemm2_..., nt=False)
            [block_m=32, ksplit=0] (source=tuned)
[fused_moe] using 2stage (kernelName1='moe_ck2stages_gemm1_...', kernelName2='moe_ck2stages_gemm2_...')
            for ('gfx942', 80, 1, 2048, 192, 128, 8, <ActivationType.Silu: 0>, ...)
```

A row can also be used with a warning, as legacy does: tuned rows are tuned for
preshuffled weights, so an fp8 per-tensor call with unshuffled weights still runs its
row but logs `tuned config found for (...) but is_shuffled=False. Tuned kernels are
optimized for preshuffled weights (preshuffle_on). Running with preshuffle_off may
produce incorrect results.`

#### d. Online tuning (opt-in)

With `AITER_ONLINE_TUNE=1`, a key with no row is tuned at its first eager call, never
during graph capture or inside `MoeEngine.forward`; an engine tunes its missing buckets
in `prepare()`, every rank together. The rows go to a file of the user's, never into the
package, and later calls find them in c. This is the target (todo 7.4); today v2 runs
legacy's flow (`dispatch/online.py`): the legacy tuner tunes the key into legacy's main
table, with legacy's files, lock and command, and v2 reads that table back.

#### e. Default ranking

Without a usable row, the default ranking (`dispatch/ranking_table.py`, its vocabulary
and checks in `dispatch/ranking.py`) picks the structure:

1. **One entry.** `ranking.entry_for(p)`: each `Entry` covers a class of problems by
   `match(...)` (set membership on `quant_type`, the dtypes, activation, gate mode,
   shuffle, g1u1, arch, shared expert). The classes are disjoint, checked statically and
   over the key grid, so the result never depends on the order of entries.
2. **One region.** `Entry.region_for(p)`: the entry's `Region`s split its class by
   `when(...)` thresholds on named scalars (`m`, `rows_per_expert`, `model_dim`,
   `inter_dim`, `experts`, `topk`, `cu_num`) and named predicates (`fmoe_1stage`,
   `padded`, ...). Regions are disjoint too; `otherwise` is the rest of the class. A
   region, or an entry in place of `otherwise`, may instead name the legacy branch
   that runs there (`legacy=`): its problems are declined back to the legacy code (the
   `a16w16_g1u0` regions that name legacy's CK 2-stage on g1u0 weights).
3. **The first feasible structure** of the region's `prefer` list, which is the only
   ordered list. The last structure of every list is feasible for every problem of the
   class, so a new shape outside the tested grid cannot run out of choices.
4. **The defaults**: each segment's `default_params(p)`, which gives the kernel,
   `block_m`, `ksplit` and `nt` that legacy's default branch runs (its
   `get_block_size_M`, `get_ksplit` and `use_nt`, and the kernels the branch names).

For example, the per-token fp8 entry, a 1:1 translation of legacy's branch:

```python
Entry(
    "fp8_per_token",
    match(quant_type=QuantType.per_Token, w1_dtype=FP8),
    regions=[
        Region(when(fmoe_1stage=True, m__gt=16), prefer=[ASM_1STAGE]),
        Region(
            when(fmoe_1stage=True, m__le=16, inter_dim_128=False),
            prefer=[ASM_1STAGE],
        ),
    ],
    otherwise=[CK_2STAGE],
)
```

An untuned bf16 key lands in the `otherwise` of the `a16w16` entry:

```text
[aiter.moe] tuned lookup: miss (tier 64)
[aiter.moe] ranking: sort | quant.a1 | ck.gemm1 | quant.inter | ck.gemm2 (a16w16[otherwise])
[aiter.moe] selected sort | quant.a1 | ck.gemm1(ksplit=0, nt=True) | quant.inter | ck.gemm2(nt=True)
            [block_m=64, ksplit=0] (source=default)
run_1stage = False, xbf16 = False, ksplit = 0 q_type = QuantType.No block_m = 64 use_nt = True, estimated_m_per_expert = 6
[fused_moe] using 2stage default for ('gfx942', 80, 64, 5120, 1536, 64, 6, <ActivationType.Silu: 0>, ...)
```

Empty kernel names (`ck.gemm1(ksplit=0, nt=True)`) mean the family's own heuristic
picks the instance at launch, as in legacy. A problem whose entry demands a tuned row
fails closed: today the FHMoE DeepSeek V4 I384 shape, which runs only the exact rows of
its dedicated table.

#### f. Lower the plan

Steps c to e end with a structure and the values it runs at. Lowering turns them into
two objects:

- a **`MoePlan`** (`dispatch/plan.py`), the decision itself: one `SegmentChoice(segment,
  params)` per segment, the source, the structure params (`block_m`, `ksplit`) and the
  `Buf` at each boundary. The explain output, the tests and the tuner read it.
- an **`MOEMetadata`** (`execute/metadata.py`), what the executor runs: the stage
  callables and the flags. It is the legacy executor's input, kept so the moved
  runners run unchanged, and everything in it is derived from the plan.

`_two_stage_plan` lowers a 2-stage structure and `_one_stage_plan` a 1-stage one; a
whole-graph structure needs neither (below). The tuner's `resolver.build(p, structure,
candidates)` goes through the same functions, so a candidate is timed as exactly what
dispatch would run.

**The inputs.** Five plan-level values: `kernelName1`, `kernelName2`, `block_m`,
`ksplit` and `nt` (plus `xbf16` and `flat` for a 1-stage plan). They come from:

- **a tuned row** (step c): its columns, read as legacy reads them (`_row_values`: a
  blank `nt` is False, a missing `xbf16` column is read from `blockscaleBf16` in the
  name). A tuner row, a structure plus a candidate per tunable segment, is first turned
  into those columns by `candidate_row`, which refuses candidates that disagree on a
  shared column such as `block_m`.
- **the defaults** (step e): each segment's `default_params(p)`. The stage 1's holds the
  plan's `kernel`, `block_m`, `ksplit` and `nt`, and its other keys are extra stage 1
  parameters (`options`), passed through unchanged; the stage 2's holds its `kernel`. A
  ranked structure with a segment that has no `default_params` is an error.

**The steps** (`_two_stage_plan`):

1. **Legacy's fix-ups to the kernel choice.** The stage 2's `stage2_kernel(p, k1, k2)`
   may rename the tuned stage 2: for a4w4 with an fp8 intermediate, an fp4 FlyDSL
   layout GEMM2 (`flydsl_moe2_layout_afp4_*`) becomes its `_afp8_` twin. An ASM stage 1
   rounds `block_m` up to one CK's stage 2 has (16, 32, 64 or 128: `asm.stage2_block_m`).
2. **Params per segment.** The segment covering GEMM1 gets `kernel=kernelName1`,
   `kernel2=kernelName2`, `ksplit`, `nt` and its options. The segment starting at GEMM2
   gets `kernel=kernelName2`, `kernel1=kernelName1` and `nt`: each stage sees the
   other's name, because some boundary formats are written in the pair's names. The
   other segments (the sort, the quant segments) get none. With a tuned row, each
   segment's `row_params(p, row)` adds what the row says beyond the names: an Opus
   stage 1 takes the row's `block_m`, and a FlyDSL MXFP4 stage marks `tuned=True`,
   which changes its bias rule.
3. **Metadata fields.** Each segment's `metadata_fields(p, params)` returns the
   `MOEMetadata` fields that follow the caller's inputs or the chosen kernel:
   `has_bias`, `stage2_has_bias`, `prequant`. A segment whose kernel fixes the tile
   returns `block_m` (and `ksplit`), which replace the plan's: an MXMOE stage 1 reads
   `BM` from its kernel name, and a CK-Tile stage 1 takes its branch's. `fuse_quant`,
   `skip_inter_quant` and `output_aux` come from the boundaries (item 6), and the
   resolver asserts that no segment returns them.
4. **The `MoePlan`.** The boundaries are each segment's `produces(p, params)` and
   `side_outputs(p, params)`, now with the kernels chosen. Every `Buf` between two
   segments is then concrete (its rows, scales and pad fixed), and `MoePlan` refuses a
   boundary with an open field.
5. **`plan_mismatch(p, plan)`** checks that the chosen
   kernels can run together. First, every segment that sets one of its
   `structure_params` (`block_m`, ...) must agree with the plan's value, or, where the
   plan has none, with the first segment setting it. Then the chain is walked again, as
   in step a but with the kernels chosen: each `Buf` of the segment's `reads_with(p,
   params)` must match the last `Buf` of that kind produced before it (`Buf.mismatch`).
   Step a read "any" where the format depends on the kernel, and `reads_with` narrows
   it. A mismatch refuses the plan with `the chosen kernels disagree: <segment> has
   block_m=32, the plan 64` or `<segment> reads <buf>, gets <buf>` (during the
   migration, the call is declined: section 3.9). Only the plan's `block_m` is checked:
   a caller's `block_size_M` replaces it at run time, as in legacy.
6. **`boundary_flags(plan)`** derives the flags that keep
   the two stages consistent from the boundaries. A segment never sets them:
   - `output_aux="opus"` when the sort writes rows `aux_sorted`;
   - `skip_inter_quant` when the `inter` buffer has scales `v2` (GEMM2 reads the v2
     layout, so there is no separate quant);
   - `fuse_quant="fp4"` or `"fp8"` when a stage 1 covering through `QUANT_INTER` writes a
     per-1x32 `inter`.
7. **The callables.** The stage 1 (`plan.covering(GEMM1)`) and the stage 2
   (`plan.starting(GEMM2)`) are built with `segment.build(p, params)`. It returns what
   the executor launches, usually a `functools.partial` of the wrapper with the kernel
   name and the problem's constants bound; the executor adds the tensors (section 3.7).
   The sort and quant segments are chosen like any other, but they are not built.
   Which variant runs (`sort`, `sort.aux`, `sort.flat`, `sort.quant_a1` or
   `sort.quant_a1_fp8`; `quant.a1`;
   `quant.inter`, or none where the stage 1 quantizes its own input or output) is part
   of the structure, decided in steps a to e. Beyond that they
   have nothing to choose: no kernel name and no `param_space`, only the plan's
   `block_m`, which the sort reads at run time because a caller's `block_size_M`
   replaces it. So `MOEMetadata`, which has slots for the two stages only, does not
   hold them: the executor calls the chosen segment's `execute`, which calls its `run`
   with the call's tensors (section 3.7).
8. **`MOEMetadata(stage1, stage2, block_m, ksplit, run_1stage, **fields)`**, with the
   fields of items 3 and 6.

For the untuned bf16 key of step e, `ck.gemm1` and `ck.gemm2` set no fields, and the
only boundary flag is `skip_inter_quant=False` (the `inter` is plain bf16). The result
is, in outline:

```python
MOEMetadata(
    stage1=partial(ck_moe_stage1, kernelName="", activation=Silu, quant_type=No,
                   dtype=bf16, splitk=0, use_non_temporal_load=True),
    stage2=partial(ck_moe_stage2_fwd, kernelName="", activation=Silu, quant_type=No,
                   use_non_temporal_load=True),
    block_m=64, ksplit=0, run_1stage=False, skip_inter_quant=False,
)
```

**A 1-stage plan** (`_one_stage_plan`) has one segment covering both GEMMs, given
`kernel`, `xbf16` and `flat`; the other segments get no params. `plan_mismatch` runs
as above, and the result is `MOEMetadata(one_stage.build(p, params), None, block_m,
ksplit, run_1stage, flat=flat)`.

**A whole-graph plan** is one segment and has no boundaries; no tuned row names
one. The segment's default params carry a legacy whole-graph implementation, which
the plan carries: `MOEMetadata(None, None, block_m, ksplit, full_impl=impl)`, run by
`FullImpl.execute`. It exists for the whole graphs legacy runs ahead of its dispatch
(`nvfp4.moe`, `impl.deterministic`) during the migration and is removed with the legacy
code (section 6.3). The gfx942 FlyDSL pipelines, which legacy runs as whole graphs
from its `impl__flydsl_gfx942__<config>` rows, are 2-stage plans in v2
(`segments/flydsl_gfx942.py`).

### 3.7 Step 5: execute

The executor (`aiter/moev2/execute/executor.py`, `run`) walks the plan. It makes
`hidden_states` contiguous where legacy does, takes the caller's `block_size_M` or else
the plan's `block_m`, calls each segment's `check_call(run)` (which raises where legacy
raises before it sorts), then each segment's `execute(run, params)` in plan order, and
applies the output contract. `run` is an `executor.Run`: the call, the `MOEMetadata`,
the plan, and `run.values`, where the segments hand their results on, keyed by `Buf`
kind: `"sorted"` (a `segments.sort.Sorted`: ids, weights, expert ids, the valid count),
`"tokens"` and `"inter"` (the tensor and its scale, None when unquantized) and `"out"`.
A side output is stored like a primary one. Under `AITER_MOEV2_CALL_CACHE=check` the
executor also checks that each segment wrote exactly the kinds its plan hands on.
Each segment runs its own ops: the stage segments subclass `segments/stage.py`'s
`Stage1` or `Stage2`, whose `execute` launches what `build` bound with legacy
`fused_moe_2stages`' arguments, and the sort and quant segments call their `run`. A
two-stage plan runs, in order:

1. **Sort** (`sort`, `sort.aux` or `sort.flat`): `run` returns `sorted_ids`,
   `sorted_weights`, `sorted_expert_ids`, `num_valid_ids` and the output buffer (the
   caller's `output` when given).
2. **The lookup after the sort.** Legacy looks the key up a second time here, keyed on
   the `hidden_states` rows (not `topk_ids`'s) and without `num_local_tokens`, the
   activation scales and the scatter flag. Its result is never run: it only logs, or
   raises where legacy raises. v2 does the same from the sort's `execute`
   (`run.after_sort`, `LocalDispatch.relookup`), so the logs and errors match.
3. **Quant A1**: the plan's `quant.a1` quantizes `hidden_states` into the GEMM1 input
   format (a no-op for bf16, or when the caller passed quantized tokens);
   `quant.a1_transposed` writes the scales transposed, for the stage 1 that reads
   tokens with scales `transposed`.
4. **Stage 1** (`Stage1.execute`): `metadata.stage1(a1, w1, w2, sorted_ids,
   sorted_expert_ids, num_valid_ids, a2, topk, block_m=..., a1_scale=..., w1_scale=...,
   sorted_weights=...)` writes the intermediate `a2`; the routing weights are applied
   here only with `doweight_stage1`. A stage 1 that also quantizes its output (it covers
   `QUANT_INTER`) writes into its own buffer (`out_buffer`) and splits values and scales
   out of it (`split_out`).
5. **Quant inter**: the `quant.inter` segment quantizes `a2` into the GEMM2 input
   format, unless the stage 1 already wrote it quantized.
6. **Stage 2** (`Stage2.execute`, through `Stage2.launch`): `metadata.stage2(a2, w1,
   w2, sorted_ids, ..., moe_out, topk, ...)` accumulates into the output, applying the
   routing weights unless stage 1 did.
7. **Output**: the result, written into the caller's `output` if one was given.

Before each launch, `hooks.record_kernel("stage1" | "stage2", partial)` hands the exact
callable to a benchmark that asked for it (`hooks.set_kernel_bench_callable`), which can
then time each kernel alone. A `per_1x32` plan takes legacy's MXFP4 branches in the same
segments: each family adds its kernel's arguments (`Stage1.stage1_args`,
`Stage2.stage2_args`), stage 1 takes both stages' arguments before it launches (as
legacy does, since taking them may raise), and a stage 2 may replace the launch
(`Stage2.launch`). What legacy decides on every MXFP4 call, the resolver decides from
the problem's call facts (`resolver.for_call`): the fused decode sort with quant
(`sort.quant_a1` in place of `sort` and `quant.a1`), whether stage 2 writes a row per
route and reduces them, and the rank-local topk ids. It does the same for the fp8
per-1x128 fused decode sort of a `per_1x128` CK 2-stage plan (`sort.quant_a1_fp8` in
place of `sort` and `quant.a1`). The inline-sort fallback (a tuned
inline-sort row this call cannot run is discarded with a warning, and the problem is
resolved again without inline-sort rows) happens before the run, in `LocalDispatch`. A
1-stage plan runs the sort and its 1-stage segment, a whole-graph plan its one segment.

### 3.8 Watching a call

- **`AITER_MOE_EXPLAIN=1`** logs, for each new problem: the problem, the feasible
  structures, each rejected segment with its reason, the tuned lookup, the ranking
  region and the selected plan with its params and source. The legacy-format log lines
  (`[fused_moe] using 2stage ...`) are logged with or without it.
- **The plan's `source`** says where it came from: `tuned`, `default` (the ranking),
  `override` (a debug variable decided, section 3.6b) or `online`.
- **Section 9** lists the common messages and what they mean.

### 3.9 During the migration

Until every path graduates, the legacy code and its entry points stay, and the flow
above is reached through them:

- **Hooks route calls.** The legacy entry points call `paths.route_to_v2(call, entry)`:
  at the top of `fused_moe` (`api`), inside the `fused_moe_` op (`op`, the local paths),
  inside `fhmoe_` (`fhmoe`), and in the comm-fused and Mega MoE entry points. It returns
  the first path enabled by `AITER_MOEV2` (section 1) whose `claims(call)` accepts the
  call, or None, and the legacy code runs the call. `claims` is cheap (dtypes, quant
  type, activation, arch), and paths are disjoint, so at most one claims a call.
- **A path limits the search.** Its `takes(problem)` repeats `claims` on the
  `MoeProblem`, and its `SEGMENTS` are the only segments the resolver may combine
  (section 6.4), so v2 cannot pick a segment for a slice that has not been ported and
  checked.
- **Declining instead of raising.** Where the end state raises, the migration hands the
  call back: the path returns `DECLINED`, and the legacy code runs the call unchanged. A
  call is declined when there is no feasible plan, a tuned row names a family no segment
  of the path owns, a segment `declines_row` (migration parity only), a ranking region
  (or an entry, for the rest of its class) is `legacy=` (a legacy branch not ported
  yet, such as CK 2-stage on g1u0 weights), a dedicated table has no exact row, the
  chosen kernels disagree, or the lookup after the sort would raise or be
  declined. The
  explain output ends with `declined: <reason>; the legacy code runs this call`; v2
  logs none of the legacy-format dispatch lines for a declined call, so legacy logs
  them once, as it always did.
- **Legacy's table variables.** v2 does not read legacy's own table variables
  (`AITER_CONFIG_FMOE`, `AITER_CONFIG_FHMOE`, `AITER_CONFIG_FMOE_STAGE2_FP8`,
  `AITER_CONFIG_FMOE_SWIGLU_LIMIT`): a call v2 takes while one legacy would read for it
  is set (for a call that names the FHMoE table only the FHMoE one; the stage-2 FP8 one
  under AITER_FLYDSL_STAGE2_FP8=1 or AITER_MXFP4_INTERMEDIATE=1; the swiglu_limit one
  for a call that reads that table) raises, naming `AITER_MOEV2_TUNED_TABLE`, which
  reads legacy tuned CSVs too, or for the stage-2 FP8 and swiglu_limit ones, whose
  rows v2 reads only from its converted copies, `AITER_MOEV2=off`; so does one under
  AITER_SELECT=power whose power table has no current v2 copy, and a stale converted
  shipped table. `AITER_CONFIG_FMOE` or `AITER_CONFIG_FHMOE` naming exactly the files
  `AITER_MOEV2_TUNED_TABLE` names with `AITER_MOEV2_TUNED_TABLE_MODE=replace` is not
  a conflict: both sides read the same rows (the MoE tuner's `--fhmoe-table` sets
  both). Calls whose legacy code reads none of these tables (`Path.tuned_tables` None:
  the mega and gfx1250 grouped paths, and a16w16's gfx1201 small-M calls) never raise
  over them. `MoeEngine` and `aiter.moev2.api` raise as well when they read such a
  group of tables (`tuned_table._check_readable`), with `AITER_MOEV2_TUNED_TABLE` or
  unsetting the variable as the remedy (`AITER_MOEV2=off` does not reach them).
- **Legacy's debug variables.** Next to `AITER_MOE_FORCE` (not in this PR yet), which
  only v2 will read (the legacy code ignores it, so it has no legacy counterpart to
  match), v2 reads each of legacy's one-off variables where the matching choice is made,
  with legacy's meaning, so that the same environment picks the same plan on both sides.
  Some of them: `AITER_USE_NT=0|1` forces non-temporal loads on or off; `AITER_KSPLIT`
  sets the default split-K, and `-1` runs tuned rows without split-K;
  `AITER_FLYDSL_FORCE` (default 1) defaults MXFP4 to FlyDSL for every activation, not
  only SwiGLU and SiTUv2; `AITER_MOE_SORT_BACKEND=opus|ck` turns off the fused auxiliary
  sort. They are read in `dispatch/overrides.py`, `segments/defaults.py`, `policy.py`,
  the segment modules (`sort.py`, `quant.py`, `flydsl.py`, `opus.py`,
  `grouped_gfx1250.py`) and `migration/fhmoe.py`. When the legacy code goes, each one
  still wanted becomes an `AITER_MOE_FORCE` list; the rest are dropped.
- **Counting** (not in this PR yet). `aiter.moev2.paths.outcomes()` counts
  served, declined and unclaimed calls per path; `AITER_MOEV2_TRACE=<file>` writes one
  JSON line per distinct outcome and call shape.
- **`aiter.moev2.api.fused_moe`** always runs on v2, whatever `AITER_MOEV2` says: it tries
  the paths that claim the call, and raises `NotImplementedError` when none claims it.

### 3.10 A complete example

One bf16 call followed from the API to the kernel launches, run twice on a gfx950 GPU
with 256 CUs with today's code (`AITER_MOEV2=a16w16 AITER_MOE_EXPLAIN=1`). The `TRACE`
lines come from wrappers put around the functions they name for this example (they are
not in the repository); the other lines are the real log. The shape is one the shipped
gfx950 tables tune (`aiter/configs/model_configs/k2_horizon_375b_bf16_tuned_fmoe.csv`):

```python
from aiter import ActivationType, QuantType
from aiter.fused_moe import fused_moe
from aiter.ops.shuffle import shuffle_weight

M, D, I, E, K = 300, 6144, 512, 192, 8      # tokens, model_dim, inter_dim, experts, topk
bf16 = torch.bfloat16
x = torch.randn(M, D, dtype=bf16, device="cuda") / 10
w1 = shuffle_weight(torch.randn(E, 2 * I, D, dtype=bf16, device="cuda") / 10, (16, 16))
w2 = shuffle_weight(torch.randn(E, D, I, dtype=bf16, device="cuda") / 10, (16, 16))
topk_weight, topk_ids = torch.topk(torch.randn(M, E, device="cuda").softmax(-1), K, dim=-1)
out = fused_moe(x, w1, w2, topk_weight, topk_ids.to(torch.int32),
                activation=ActivationType.Silu, quant_type=QuantType.No)
```

`w1` holds the gate and the up projection (`2 * I` rows: g1u1), and `shuffle_weight`
sets `is_shuffled` on the weights it returns. Below, `G1` and `G2` stand for the two
kernels the tuned row names:

```text
G1 = moe_ck2stages_gemm1_256x64x64x128_1x4_TypeCast_v1_Nswizzle0_Quant0_MulRoutedWeight0_silu_B16_B16_B16
G2 = moe_ck2stages_gemm2_256x64x128x128_1x4_TypeCast_v1_Nswizzle0_Quant0_MulRoutedWeight1_B16_B16_B16
```

**1. Entry (section 3.2, and 3.9 for the hooks).** The hook at the top of `fused_moe`
finds no active path at the `api` entry. `fused_moe` calls the `fused_moe_` op, whose
hook asks again at `op`, and `a16w16` claims the call (bf16 weights, `QuantType.No`,
gfx950, Silu, separated gate and up):

```text
TRACE route_to_v2(entry='api') -> None
TRACE route_to_v2(entry='op') -> a16w16
```

In the end state there are no hooks: `fused_moe` goes straight to the prologue.

**2. Prologue (3.3).** `w1` has twice `inter_dim` rows, so `isG1U1`; the caller chose
no block size:

```text
TRACE prologue: M=300 topk=8 E=192 model_dim=6144 inter_dim=512 isG1U1=True dtype=torch.bfloat16
      activation=ActivationType.Silu quant_type=QuantType.No block_size_M=None
```

**3. Problem (3.4).** The key's first value is the bucket, `get_padded_M(300) = 512`
(the next power of two), and its last but one is the shuffled flag, read from
`w1.is_shuffled`:

```text
TRACE dispatch_key args=(512, 6144, 512, 192, 8, torch.bfloat16, torch.bfloat16, torch.bfloat16,
      <QuantType.No: 0>, True, <ActivationType.Silu: 0>, False, 0, 0, True, <GateMode.SEPARATED: 'separated'>)
TRACE problem: gfx950 M=512(bucket 512) H=6144 I=512 E=192 k=8
            act_in=bfloat16/none w=bfloat16/none silu separated shuffled
```

**4. Cache (3.5).** The first call misses, so the problem is resolved.

**5. Resolve (3.6).** The explain output, step by step:

```text
[aiter.moe] problem: gfx950 M=512(bucket 512) H=6144 I=512 E=192 k=8
            act_in=bfloat16/none w=bfloat16/none silu separated shuffled
[aiter.moe] feasible structures (4):
[aiter.moe]    S1 sort | quant.a1 | ck.gemm1 | quant.inter | ck.gemm2
[aiter.moe]    S2 flydsl942.sort | flydsl942.gemm1 | flydsl942.gemm2 | flydsl942.reduce
[aiter.moe]    S3 flydsl942.sort | flydsl942.gemm1 | flydsl942.gemm2_atomic
[aiter.moe]    S4 flydsl942.sort_decode | flydsl942.gemm1_decode | flydsl942.gemm2_decode
[aiter.moe] rejected: asm.fmoe_1stage (arch gfx950 not in {gfx942}; act_in bfloat16/none not in
            {float8_e4m3fn/1x128}; ...; act_in bfloat16/none not in {bfloat16/1x32})
[aiter.moe] tuned lookup: kernelName1='G1' kernelName2='G2'
[aiter.moe] selected sort | quant.a1 | ck.gemm1(kernel=G1, kernel2=G2, ksplit=0, nt=False) | quant.inter
            | ck.gemm2(kernel=G2, kernel1=G1, nt=False)  [block_m=64, ksplit=0] (source=tuned)
[fused_moe] using 2stage (kernelName1='G1', kernelName2='G2') for ('gfx950', 256, 512, 6144, 512, 192, 8,
            <ActivationType.Silu: 0>, 'torch.bfloat16', 'torch.bfloat16', 'torch.bfloat16', 'QuantType.No', True, False)
```

- a. Two structures are feasible. `asm.fmoe_1stage` is out: its `Cap` for this format
  is gfx942-only, and each of its other `Cap`s needs another activation format.
- b. No debug override is set.
- c. The shipped table has a row for this key (bucket 512, 256 CUs): structure `S1`,
  `ck.gemm1` at `G1` and `ck.gemm2` at `G2`, both with `block_m` 64. The row has no `nt`
  value, so `nt` is False. Steps d and e do not run.
- f. Lowering. No segment sets a field: no bias, and with plain bf16 kernels no
  `fuse_quant`, `skip_inter_quant` or `output_aux`. `plan_mismatch` passes, since the
  two candidates agree on `block_m`, and the boundaries set none of the flags: the sort
  writes plain rows and the intermediate is plain bf16. The metadata:

```text
TRACE   -> metadata: block_m=64, ksplit=0, run_1stage=0, has_bias=False, fuse_quant='',
                     output_aux=False, skip_inter_quant=False, full_impl=None, ...
TRACE   -> metadata.stage1 = partial(ck_moe_stage1, kernelName=G1, activation=Silu,
                     quant_type=No, dtype=torch.bfloat16, splitk=0, use_non_temporal_load=False)
TRACE   -> metadata.stage2 = partial(ck_moe_stage2_fwd, kernelName=G2, activation=Silu,
                     quant_type=No, use_non_temporal_load=False)
```

The `[fused_moe]` line is legacy's log line, which v2 writes with or without
`AITER_MOE_EXPLAIN`.

**6. Execute (3.7).** The plan's segments run in order (`sort`, `quant.a1`, `ck.gemm1`,
`quant.inter`, `ck.gemm2`), at the plan's `block_m` 64:

```text
TRACE sort.run((300, 8) int32, (300, 8) float32, 192, 6144, torch.bfloat16, 64 ...)
      -> ((14720,) int32, (14720,) float32, (230,) int32, (2,) int32, (300, 6144) bfloat16)
TRACE resolver.resolve #2 (shape.m=512)                 <- the lookup after the sort
TRACE quant.a1.run(<QuantType.No: 0>, (300, 6144) bfloat16, None, torch.bfloat16, None ...)
      -> ((300, 6144) bfloat16, None)
TRACE launch ck_moe_stage1(kernelName=G1, block_m=64, args=((300, 6144) bfloat16,
      (192, 1024, 6144) bfloat16, (192, 6144, 512) bfloat16, (14720,) int32, (230,) int32,
      (2,) int32, (300, 8, 512) bfloat16, 8))
TRACE quant.inter.run(<QuantType.No: 0>, (300, 8, 512) bfloat16, None, torch.bfloat16, None, 300 ...)
      -> ((300, 8, 512) bfloat16, None)
TRACE launch ck_moe_stage2_fwd(kernelName=G2, block_m=64, args=((300, 8, 512) bfloat16,
      (192, 1024, 6144) bfloat16, (192, 6144, 512) bfloat16, (14720,) int32, (230,) int32,
      (2,) int32, (300, 6144) bfloat16, 8))
```

- **Sort.** The 2400 routed rows (300 tokens × topk 8) are grouped by expert into blocks
  of 64. The buffers are sized for the worst case, every expert's last block partly
  empty: `300·8 + 192·64 − 8 = 14680` rows, rounded up to 230 blocks of 64, so
  `sorted_ids` and `sorted_weights` have 14720 entries and `sorted_expert_ids` (one
  expert per block) 230; `num_valid_ids` says how many are used. The last output is the
  `(300, 6144)` output buffer.
- **The lookup after the sort** is keyed on the `hidden_states` rows, here also bucket
  512, without the features it drops. It is cached apart from the first lookup, so the
  first call resolves twice and logs the explain and `[fused_moe]` lines twice; the
  legacy code (`AITER_MOEV2=off`) logs its line twice too. Its result is not run.
- **Quant A1 and quant inter** return their input: with `QuantType.No` there is
  nothing to quantize.
- **Stage 1** (`G1`, `MulRoutedWeight0`: no routing weights, since `doweight_stage1`
  is False) reads the sorted rows of `x` and writes `silu(gate) * up` for each routed
  row into `a2`, `(300, 8, 512)`.
- **Stage 2** (`G2`, `MulRoutedWeight1`) multiplies `a2` by `w2`, scales each row by its
  routing weight and accumulates the 8 rows of each token into the output.

**7. The second call** with the same shapes repeats steps 1 to 3, hits the cache in
step 4 (no explain or `[fused_moe]` lines), and runs step 6 as above:

```text
TRACE call 2: resolver.resolve ran 0 times; out (300, 6144) bfloat16
```

**The result.** Against `aiter.moev2.reference.torch_moe` (fp32 on the unshuffled
weights), the largest absolute error is 0.0039 for an output peak of 0.62. With
`AITER_MOEV2=off`, the legacy code picks the same two kernels and gives the same
error. (Not in this PR yet: `aiter.moev2.paths.outcomes()` counts both calls,
`{('op', 'a16w16', 'served'): 2}`.)

---

## 4. Case A: a new instance of an existing family

For CK, FlyDSL, Opus, ASM, MXMOE and CK-Tile, each segment's `param_space(p)` reads the
family's own instance list, filtered by the problem the way the legacy tuner filters it.
Examples: `ck_param_space` reads the CK instance dicts
(`gemm_moe_ck2stages_common.py`), `opus_param_space` reads
`opus_a8w4_stage1_instances_for_shape` and `get_opus_a8w4_stage2_kernels`.

So for a new instance:

1. Add it to the family's list (and build it, for compiled families).
2. Check that both tuners see it:

   ```bash
   python tests/moe_dispatch/param_space_checks.py --check
   ```

   This compares, on every simulated arch, the candidates of v2's segments with the
   legacy tuner's generators, for the families listed in its `_families()`. Adding the
   instance to the shared list keeps them equal.
3. Tune the shapes it is meant for (section 7) and ship the rows in the legacy tables as
   today, then regenerate v2's copy:

   ```bash
   python tests/moe_dispatch/convert_tables.py --update
   ```

4. Run the CPU gates of section 8.

Every CPU gate except `convert_tables.py` reads a frozen copy of the tables
(`tests/moe_dispatch/golden/inputs/`: the main, FHMoE and swiglu_limit tables, which
legacy reads by default), so that tuning PRs do not change them. Your new
rows are invisible to them until the copy is refrozen, in a PR of its own: refresh the
copy, update the two golden files, then run all the gates of section 8, since the
coverage and the known declines can change too:

```bash
python tests/moe_dispatch/snapshot.py --refresh-inputs
python tests/moe_dispatch/snapshot.py --update
python tests/moe_dispatch/row_params_checks.py --update
```

If the instance's name does not follow its family's grammar, `kernel_names.parse` raises
`KernelNameError`, and dispatch declines the row ("unknown kernel name ..."): fix the
name or the grammar (6.2).

---

## 5. Case B: a new capability of an existing kernel

Each segment says what it supports with `Cap`s (`segments/base.py`). A field left `None`
means "any"; a set means membership; `features` and `extras` must list every feature and
extra the problem has; `facts` names the call facts the segment needs. Anything a
problem has that no `Cap` declares rejects the segment, so a new input never reaches a
kernel that would silently ignore it. How each kind of problem field is matched, and
which kind a new one should be, is in the `MoeProblem` docstring.

To add, say, Gelu to a stage 1 that now supports it:

1. Implement it in the kernel and its wrapper.
2. Add `"gelu"` to the `activation` set of the segment's `Cap`s (often a shared helper,
   such as `_cap` in `segments/ck.py` or `a8w4_caps` in `segments/mxfp4.py`).
3. If the new combination is also a new tuning space, make `param_space` list it.
4. Check that the path lets the call in. A path's `claims(call)` and `takes(problem)`
   filter calls before any segment sees them (`aiter/moev2/migration/local.py`):
   `local.why_not` (a path's `claims` is `why_not(call) is None`) limits activation,
   gate mode, activation parameters, bias and padding (its `activations=`,
   `gate_modes=`, `act_params=`, `bias=`, `pads=` arguments), and
   `local.key_args_supported` the same at the key level. `why_not` takes
   `ActivationType` values, `key_args_supported` lower-case
   names (`"gelu"`). Widening a `Cap` alone does not route a new activation or feature
   to v2; widen the path's arguments too, in both functions.

An activation clamp (`swiglu_limit`) is a capability too. `moe_limits.activation_clamp`
reads the caller's value once, at the entry, into `ActSpec.swiglu_limit` (the clamp, or
None): SiLU clamps at a positive finite value (None, 0 and inf do not clamp); Swiglu
clamps at 7.0 for None and 0, not at all for inf, else at the value; other activations
and g1u0 calls ignore it. A stage 1 that covers `Op.ACT` lists in `Cap.clamps` what its
kernels apply per activation kind: `RUNTIME` for a kernel that takes the call's value
(and runs unclamped), or the fixed values it builds in (`FIXED_SWIGLU`: Swiglu at 7.0
only). A kind it does not list runs unclamped only. A kernel that clamps only under
conditions a `Cap` cannot express (CK's SiLU: no split-K, `inter_dim % 128 == 0`)
rejects such rows in `check_row` and returns no `default_params` there; the ranking then
needs a later structure that applies the clamp, or the call is declined.
5. Run `coverage_checks.py --check` (section 8). It prints, per path, the grid keys of
   each kind (`plan`, `gap`, `legacy`, `row`); compare the counts before and after.

Remember the transition rule: if legacy does not run that combination the same way,
keys that legacy serves would change. The CPU differential (`differential.py --check`)
fails on any such key. Either legacy gets the same change, or the combination stays a
gap that v2 declines back to legacy until the migration is complete.

---

## 6. Case C: a new kernel family, step by step

The running example is a hypothetical family **Acme**: a new bf16 stage 2 for the
`a16w16` path (unquantized bf16/fp16), named in tuned rows as

```text
acme_moe2_bf16_t64x256_w4        (stage 2, tile 64 x 256, 4 waves)
```

A bf16 stage 2 subclasses `Stage2` (`aiter/moev2/segments/stage.py`), whose `execute`
launches it with the standard arguments. A per-1x32 format (MXFP4, mxfp8) also adds its
kernel's arguments (`stage1_args`, `stage2_args`) and may replace the launch
(`Stage2.launch`); copy the closest segment in `segments/mxfp4.py` (the FlyDSL and MXMOE
segments; their wrappers are in `segments/flydsl.py` and `segments/mxmoe.py`),
`segments/opus.py` or `segments/ck_tile.py` for those.

### 6.1 Write the kernel wrapper

Put it next to the other ops (for example `aiter/ops/acme_moe.py`). `Stage2.execute`
calls a stage 2 like this:

```python
metadata.stage2(
    a2, w1, w2, sorted_ids, sorted_expert_ids, num_valid_ids, moe_out, topk,
    w2_scale=..., a2_scale=..., block_m=..., sorted_weights=...,
)
```

and `Stage1.execute` a stage 1 like this:

```python
metadata.stage1(
    a1, w1, w2, sorted_ids, sorted_expert_ids, num_valid_ids, a2, topk,
    block_m=..., a1_scale=..., w1_scale=..., sorted_weights=...,
)  # returns a2
```

`metadata.stage1` / `stage2` are whatever your segment's `build` returns, usually a
`functools.partial` of the wrapper with the kernel name and problem-fixed arguments bound.
So the wrapper's signature is:

```python
def acme_moe_stage2(
    a2,
    w1,
    w2,
    sorted_ids,
    sorted_expert_ids,
    num_valid_ids,
    out,
    topk,
    *,
    kernelName,
    w2_scale=None,
    a2_scale=None,
    block_m=None,
    sorted_weights=None,
): ...
```

`sorted_weights` is passed to stage 2 only when the routing weights are applied there
(no `doweight_stage1`). The output buffer `out` is accumulated into.

### 6.2 Teach `kernel_names.py` the family's grammar

v2 classifies tuned kernel names only through `aiter/moev2/dispatch/kernel_names.py`.
`parse(name)` returns a `KernelName(family, stage, fields)`, and
`parse(n).format() == n` must hold for every shipped name. Add:

```python
ACME = "acme"  # acme_moe{1,2}_<dtype>_t<M>x<N>[_opts]

_ACME = re.compile(
    r"acme_moe(?P<stage>[12])_(?P<dtype>[a-z0-9]+)_t(?P<tile_m>\d+)x(?P<tile_n>\d+)"
    r"(?P<opts>(?:_[A-Za-z0-9]+)*)"
)


def _parse_acme(m):
    fields = {
        **_ints(m, "tile_m", "tile_n"),
        "dtype": m["dtype"],
        "opts": _opts(m["opts"]),
    }
    return int(m["stage"]), fields


def _format_acme(k):
    f = k.fields
    return f"acme_moe{k.stage}_{f['dtype']}_t{f['tile_m']}x{f['tile_n']}{_join_opts(f['opts'])}"
```

Then add `ACME` to `FAMILIES`, `_format_acme` to `_FORMATTERS`, and the
`(ACME, _ACME, _parse_acme)` triple to the loop in `parse`. Check that no existing
pattern also matches your names. `tests/test_moev2_dispatch.py::
test_every_shipped_kernel_name_parses_and_round_trips` covers shipped names; add an
edge-case test of your own grammar (6.6).

### 6.3 Write the segment

Create `aiter/moev2/segments/acme.py`. The class attributes and methods, in the order
the resolver uses them:

```python
"""Acme bf16 stage 2 (`aiter.ops.acme_moe`), v2 only: a user's tuned table runs it."""

import functools

from aiter.ops.acme_moe import acme_moe_stage2, acme_stage2_instances

from ..dispatch import kernel_names
from ..dispatch.buf import Buf
from ..dispatch.ops import Op
from ..problem import ScaleSpec
from .base import Params, RowRejection
from .ck import a16w16_caps
from .defaults import TUNE_BLOCK_MS, tunable
from .stage import Stage2


class AcmeGemm2(Stage2):  # Stage2.execute launches what `build` returns
    name = "acme.gemm2"  # <family>.<stage>[_variant]; unique
    prefixes = (kernel_names.ACME,)  # the families whose tuned rows it runs
    covers = (Op.GEMM2, Op.REDUCE)  # a stage 2
    reach = "hibernating"  # no shipped row runs it; see 6.5

    @property
    def capabilities(self):
        # Start from a helper that describes the format; narrow it to what the kernel
        # really supports. Anything not declared rejects the segment.
        return a16w16_caps()

    def owns(self, kernel) -> bool:
        return (
            kernel is not None
            and kernel.family == kernel_names.ACME
            and kernel.stage == 2
        )

    # Boundaries: what it reads from earlier segments, what it hands on.
    def reads(self, p):
        return (Buf("sorted", None), Buf("inter", p.act_in))

    def produces(self, p, params):
        return Buf("out", ScaleSpec(p.out_dtype))

    # Tuned rows.
    def check_row(self, p, row, kernel_name1=""):
        if p.shape.model_dim % 256:
            return RowRejection(
                "[fused_moe] Acme stage 2 needs model_dim % 256 == 0; "
                "using default heuristics"
            )
        return None

    def row_params(self, p, row):
        return {}  # what the row sets besides the kernel names

    # Launch.
    def build(self, p, params):
        return functools.partial(acme_moe_stage2, kernelName=params.kernel)

    # Tuning: one Params per candidate.
    def param_space(self, p):
        if not (self.accepts(p) and tunable(p)) or p.shape.model_dim % 256:
            return ()
        return tuple(
            Params(kernel=name, block_m=block_m)
            for block_m in TUNE_BLOCK_MS
            for name in acme_stage2_instances(block_m=block_m)
        )
```

What each part is for:

- **`capabilities`**: what the kernel can compute. `reject_reason(p)` comes from the
  `Cap`s. Override it only for a check a `Cap` cannot express, and keep the last
  structure of a ranking list free of such checks (ranking rule R6).
- **`reads` / `produces` / `side_outputs`**: the op chain fixes which kinds these are
  (`dispatch/ops.py` docstring): `produces` is the output of the last op the segment
  covers; `side_outputs` (default none) the outputs of its earlier ops that a later
  segment reads; `reads` what its ops read from before it. `coverage_checks.py`
  reports a segment whose declarations break those rules. The resolver chains segments
  whose formats match. A field of a `Buf` in `reads` left `None` accepts any value.
  `produces` returns one concrete value per field (`rows` one of its kind's `ROWS`,
  `scales` one of `SCALES` in `dispatch/buf.py`; add a new one there, with its
  meaning). If your kernel fixes a format only once its kernel is chosen,
  narrow it in `produces(p, params)` from `params`, and in `reads_with(p, params)`, as
  `OpusGemm2` does. If your stage 1 also quantizes its
  output for stage 2, its `covers` ends at `Op.QUANT_INTER` and it produces stage 2's
  input format. Without `per_1x32` (`Stage1.execute`) it must then provide `out_buffer`
  (the buffer it writes) and `split_out` (the values and scales from it), as
  `AsmStage1Blockscale` does (`segments/asm.py`); a `per_1x32` stage 1 drives a fused
  quant through `fuse_quant` instead.
- **`check_row`**: a row this segment cannot run is discarded, with the warning legacy
  would log (or `RowRejection(None)` for a silent discard), and dispatch falls back to
  the default ranking. `fits_row` is different: it says this structure cannot run the
  row but another one may (a fused segment whose row its unfused fallback also runs),
  so nothing is logged and the row goes to that structure. `declines_row` sends the
  call back to legacy, and exists only for migration parity. A new family should not
  need it.
- **`Cap.facts`**: for a kernel that only some calls of a key can feed (their tensors'
  dtypes, contiguity or sizes), require the call fact that says so (add it to
  `CallFacts` and `local.call_facts` if it is new). Give the same row a fallback
  structure that needs no fact, so the row still runs without it (`fits_row` above,
  `mxmoe.gemm1_unsorted` for an example). A segment whose `Cap`s require facts is
  never the last structure of a ranking region.
- **`row_params`**: whatever the row sets besides `kernelName1/2`, for example
  `{"block_m": int(row["block_m"])}`.
- **`structure_params`**: the parameters, set by the segment's own `params`, that
  change a boundary buffer or a buffer size, so that every segment of a plan must agree
  on them. The resolver hands a segment the plan's value of each one it declares and
  does not set, and fails a plan in which a segment sets one to another value; the
  tuner measures each value as a separate structure. For example the Opus stage 1
  declares `block_m`, which its kernel fixes. A segment that runs at the plan's
  `block_m`, as `CkGemm2` and the Acme sample do, declares nothing.
- **`param_space`**: the candidates the tuner may try for `p`. Return `()` for a problem
  the segment does not accept, one that is not tuned (`defaults.tunable`), or one whose
  row dispatch would discard. Each `Params` holds `kernel` and the structure values the
  other segments must share (`block_m`, `nt`, `ksplit`). Only the fields a tuned row has
  a column for are allowed: `kernel`, `block_m`, `ksplit`, `nt`, `xbf16` and `flat`
  (`resolver.candidate_row` raises on any other). Encode any other option in the kernel
  name.
- **`default_params`**, only for a segment the default ranking lists (`reach =
  "ranked"`) or the resolver runs ahead of the dispatch (`"ahead"`): the parameters it
  runs at without a tuned row (for a stage 1 also the warning legacy logs then,
  `default_warning`); `None` otherwise.
- **`metadata_fields`**: `MOEMetadata` fields the segment sets
  (`aiter/moev2/execute/metadata.py`), for example `has_bias`. The resolver derives
  `fuse_quant`, `skip_inter_quant` and `output_aux` from the boundaries and asserts if a
  segment sets them.
- **Stateful kernels** (symmetric memory, compiled bundles, workspaces) also declare
  `stateful = True` and implement `workspace_bytes`, `prepare`, `health`, `reset`,
  `release` and `abort`. Those run under `MoeEngine`; read `segments/mega_moe_v2.py`.
- **`execute`**: every segment of a plan has one; `executor.run` calls them in plan
  order. A stage 1 or stage 2 inherits it from `Stage1` or `Stage2` and needs nothing
  here (the per-1x32 hooks above aside). A segment that is neither overrides
  `execute(run, params)`: it
  reads what it consumes from `run.values` by `Buf` kind (`run.values["sorted"]`,
  `"tokens"`, `"inter"`), launches, records each launch with
  `hooks.record_kernel("stage1" | "stage2", partial)` and stores what it produces
  (`run.values["out"]` for the last one), its side outputs included. A fused kernel or
  a kernel of several launches with new rows or scales between them (added to `ROWS`
  or `SCALES`) is
  written this way: `mxmoe.gemm1_unsorted` (`segments/mxfp4.py`) sorts and runs GEMM1
  in one launch, covers `(Op.SORT, Op.QUANT_INTER)`, reads only `CALL_INPUT` and hands
  the routing on as a side output for GEMM2.
- **Not a whole-graph implementation.** `FullImpl` (`segments/full_impl.py`) runs
  the whole graphs legacy runs ahead of its dispatch, as legacy does, and is deleted
  with the legacy code. Do not register a new kernel in `aiter.fused_moe_registry`: a
  whole-graph implementation picks its own algorithm and launches out of v2's sight
  (one segment from the sort to the reduction), so the plan, the ranking and the tuner
  cannot see its parts. Write a kernel of several launches as a chain of segments, each
  covering its ops and declaring its boundary `Buf`s (a new arrangement is a new `ROWS`
  or `SCALES` value), each with its `execute` (above), as the gfx942 FlyDSL pipelines
  are (`segments/flydsl_gfx942.py`: a sort, a stage 1 that quantizes its input and
  output itself, a Down and a routing sum, each its own launches).

### 6.4 Add it to a path

Add an instance to the path's `SEGMENTS` (`aiter/moev2/migration/a16w16.py` here):

```python
from ..segments.acme import AcmeGemm2

SEGMENTS = (
    Sort(),
    QuantA1(),
    CkGemm1(),
    QuantInter(),
    CkGemm2(),
    AcmeGemm2(),
    *GFX942_SEGMENTS,
    AsmFmoe1Stage(),
)
```

The resolver now finds `sort | quant.a1 | ck.gemm1 | quant.inter | acme.gemm2` feasible
wherever the `Cap`s and the boundaries allow it.

If no existing path claims your format (a new quant type or dtype combination), write a
new path module modeled on `migration/a16w16.py`:

- `claims(call)`: which calls it takes;
- `takes(problem)`: the same, at the key level. `tests/test_moev2_dispatch.py::
  test_claims_and_takes_agree_on_key_fields` and `test_the_paths_take_disjoint_keys`
  check that `claims` and `takes` agree and that no two paths take a key;
- `why_not(call)` (on `local.why_not`), with `claims(call)` as `why_not(call) is None`;
- `LOCAL = local.LocalDispatch(SEGMENTS, takes)` and `paths.register(paths.Path(...))`
  with `why_not=`, `segments=`, `takes=`, `dispatch_record=`,
  `resolve=LOCAL.resolve_call` (used by `MoeEngine.prepare`) and `entry="op"`, as
  `a16w16.py` does. Without `segments` and `takes`, the ranking, coverage, row-params
  and build checks skip the path silently; without `dispatch_record`, the CPU
  differential does;
- `ARCHS`: the archs it claims. Claim an arch only where a GPU differential has run.

Then register the path's name where the code and the tests list paths:

- `aiter/moev2/paths.py`: `PLANNED` (`AITER_MOEV2` rejects any other name) and
  `_BUILTIN_MODULES`, which imports the module on first use;
- `tests/test_moev2_dispatch.py`: `_LOCAL_PATHS`, the call factory of each path (the
  `call = {...}` dict; a missing path is a `KeyError`) and the `owners` list;
- `tests/moe_dispatch/gpu_suites.py`: `PATHS` (`--path` accepts only these);
- `tests/moe_dispatch/gpu_differential.py`: `_CASES`, the inputs of the path's format
  in `_make_call`, and for `--synth-table` the path's quant type in `_ROWS` (not in
  this PR yet: `--model-table`, with `row_path` and `_row_case`);
- (not in this PR yet) `tests/moe_dispatch/cross_checkout.py`: `PATHS`;
- ranking entries for the keys it takes, or `tests/moe_dispatch/known_declines.py`
  entries; otherwise `coverage_checks.py` reports each key legacy runs as a gap.
- `tests/moe_dispatch/known_unclaimed.py`: the entries of the keys the path now takes
  go (the check fails on an entry no key matches). A key legacy runs that no path takes
  must be listed there.
- `tests/moe_dispatch/known_call_gaps.py`: a gap the path now takes goes (its probe in
  `tests/test_moev2_coverage.py` fails). A call the path refuses for a reason the key
  grid does not hold (a call argument, state besides the arguments, an arch outside
  the grid, another entry) must be listed there, and a new entry parameter
  classified.

### 6.5 Decide how dispatch reaches it: `reach`

`reach` says how dispatch gets to the segment without a tuned row.
`coverage_checks.py --check` enforces it:

| `reach` | Meaning | Checked |
|---|---|---|
| `"tuned"` | Only tuned rows run it, as in legacy | It is in no ranking entry, and some shipped row runs it |
| `"hibernating"` | Nothing ships that runs it; only a user's v2 tuned table (`AITER_MOEV2_TUNED_TABLE`) or a test | It is in no ranking entry, no shipped row runs it, and it has a GPU test in `tests/moe_dispatch/hibernating.py` |
| `"ranked"` | Some default-ranking structure lists it | It is in a ranking entry |
| `"ahead"` | Legacy runs it before its dispatch, from call facts (`ahead_of_dispatch`); the resolver runs it where it is feasible, ranking nothing and reading no tuned row | It is in no ranking entry, and it is `ahead_of_dispatch` (only such segments are) |

A v2-only family with no shipped rows starts as `"hibernating"`. Register its GPU test:

```python
# tests/moe_dispatch/hibernating.py
TESTS = {"acme.gemm2": "tests/test_moev2_acme.py::test_acme_gemm2_matches_reference"}
```

Once rows naming it ship (legacy branch added, section 1), it becomes `"tuned"`. The
gate reads the frozen copy of the tables (section 4), not the live ones: rows that ship
after the last freeze leave the segment `"hibernating"` until the inputs are refreshed
(`snapshot.py --refresh-inputs`), and then the gate requires `"tuned"`.

**Ranking it** (making it a default without a tuned row) is a behavior change, and waits
until the migration is complete; it then comes as a PR of its own. Today the
ranking table only translates legacy: rule R10 (in the docstring of `ranking_table.py`)
requires each entry to port one legacy `get_2stage_cfgs` branch 1:1, and rule R8
requires every region to be reached by some key of the grid. A region for keys legacy
does not serve breaks the CPU differential instead: there v2 would plan a key on which
legacy raises. A provider may propose where a new structure should rank; the refit
report (`aiter/moev2/tuning/refit_ranking.py`, GPU;
`tests/moe_dispatch/ranking_report.py` runs it over a committed key sample) measures how
far each structure's default plan is from the tuner's best plan, and prints hints for
the ranking table. It changes nothing.

### 6.6 Tests

**CPU unit tests.** Add a `tests/test_moev2_acme.py` (or extend the closest
`tests/test_moev2_*.py`), run with `HIP_VISIBLE_DEVICES=` (section 8). Test:

- the grammar: names parse, round-trip, and are not claimed by another family;
- `owns`: your names only, stage 2 only;
- the `Cap`s: a problem you support is accepted, and each unsupported field rejects with
  a readable reason (`segment.reject_reason(p)`);
- the chain: the plans of `resolver.feasible_plans(p, SEGMENTS)` (it returns
  `(plans, rejected)`) contain your structure for a supported problem, and not for an
  unsupported one;
- tuned rows: with a one-row v2 plan file naming your structure and an Acme candidate
  (`AITER_MOEV2_TUNED_TABLE`; `tests/test_moev2_tuning.py` writes such a row with
  `cli._plan_row` and `tuned_plans.COLUMNS`), the call at that exact key resolves to
  your structure, and a candidate outside `param_space(p)` is refused with its warning.
  `resolver.build(p, structure, candidates)` builds a plan from chosen candidates
  directly. Once legacy-format rows name the family (a legacy branch exists), test also
  that `check_row` refuses what it should and that `row_params` reads the row;
- `param_space`: lists the instances the kernel supports, and nothing for problems it
  refuses (`tunable`, `accepts`);
- `build`: binds the kernel name.

Make each test fail if you break the line it is about (delete a `Cap` field, return the
wrong stage in `owns`, drop a `check_row` condition): a test that still passes then
proves nothing.

**GPU test of the kernel.** Compare its output with the torch reference
(`aiter/moev2/reference/torch_moe.py`) on a few shapes, through
`fused_moe` with `AITER_MOEV2=<path>` and a one-row tuned table naming your kernel.
For a hibernating segment this is the test listed in `hibernating.py`. It sits next to
the CPU tests, so it must skip when no GPU is visible (`if not
torch.cuda.is_available(): pytest.skip("needs a GPU")`).

**GPU differential**, when legacy runs the family too: add cases to the path's tuple in
`tests/moe_dispatch/gpu_differential.py` (`_CASES`), or (not in this PR yet) tuned rows
to a shipped table, which `--model-table` picks up. It compares, per case, legacy and
v2: the dispatch log lines (of a call after a warm-up, with the cached dispatch
decisions cleared), the errors, every kernel launch (function, scalar arguments, tensor
dtypes, shapes and values; not the output buffers, nor the values of a split-K stage 1's
output, made from partials it accumulates with atomics, and of stage 2's activation and
scale made from it) and the outputs:

```bash
python tests/moe_dispatch/gpu_differential.py --path a16w16
python tests/moe_dispatch/gpu_differential.py --path a16w16 --synth-table
python tests/moe_dispatch/gpu_differential.py --path a16w16 --model-table all   # not in this PR yet
```

Each case ends `ok`, `FAIL`, `KNOWN` (v2 declines it as `known_declines.py` lists it) or
`LEGACY`: legacy's own runs explain every difference of v2 from legacy's first run, so
the case is undecided. That is, v2's launch arguments differ only at elements where
another legacy run differs too, and each element of its output is no farther off than
twice what legacy's runs vary there, or than a bound for its row of 4 to 16 ulps of the
row's peak, taken over the elements where legacy's runs agree within 16 ulps (some
legacy kernels race or read memory nothing wrote; GEMM2's atomics vary by a few ulps).
`ok` needs equal launches, and an output within `_check_output` and within the same
check against legacy's first two runs. The exit status
is 1 on a failure or a skipped case, else 2 on an undecided case, else 0. A `LEGACY`
case says nothing about v2 where legacy varies: find the legacy kernel that varies (run
legacy alone). A `FAIL` stands; rerunning it only helps to diagnose it.

### 6.7 The kernel-name map

`aiter/moev2/kernel_name_map.csv` lists every legacy kernel-name pattern with its v2
segment, v2 name, parameters and status. No code reads it, but reviewers do. A v2-only
family has no legacy name and needs no row. When you add the legacy branch, add a row
for the family:

```text
acme_moe2_*,2,,acme.gemm2,(same),block_m=the row's,mapped: an Acme bf16 stage 2 instance
```

---

## 7. Tune it

The v2 tuner writes v2 plan files, which v2 dispatch reads through
`AITER_MOEV2_TUNED_TABLE`. It needs no change for a new segment: it reads `param_space`.

```bash
python -m aiter.moev2.tuning my_keys.csv -o my_plans.csv --paths a16w16 --devices 0,1,2,3
```

- `my_keys.csv` is in the legacy untuned format (`token,model_dim,inter_dim,expert,
  topk,act_type,dtype,q_dtype_a,q_dtype_w,q_type,use_g1u1,doweight_stage1`), or use
  `--keys-from <tuned csv>` to retune the keys of a tuned table.
- `my_plans.csv` is a v2 plan file: one row per (key, path), the winning structure
  (segment names) and each tunable segment's candidate. `<output>.log.csv` holds every
  structure measured, its time, and why the others failed.
- Use the plan file directly with `AITER_MOEV2_TUNED_TABLE` (section 1).
- `--comm-fused` (with `--tp`, default 8, and optionally `--comm`) tunes each key's TP
  call with its collective (path `comm_fused`) on a group of `--tp` devices, into TP rows
  of the same plan file.
- The legacy `TUNE_ONLY` filter keeps working; a new family's segments are left out of
  it unless you add them to `TUNE_ONLY_SEGMENTS` in `aiter/moev2/tuning/candidates.py`.

To check a table's rows (the legacy tuner's `--run_config`), time them through v2
dispatch reading that table alone (`AITER_MOEV2_TUNED_TABLE` in replace mode):

```bash
python -m aiter.moev2.tuning --run-config my_plans.csv -o report.csv --devices 0
```

Each key runs once through `aiter.moev2.api.fused_moe`, its output checked against the
torch reference, and is timed in its deployment mode (`--mode graph` for the device
time the legacy run reports). The report gives per row the plan dispatch ran, whether
it is the row's, the time and the errors, and the status (`ok`, `unused`, `mismatch`,
`error`); the exit status is 1 when a row is not `ok`. The tables may be v2 plan files
or legacy tuned CSVs; without a table, `--run-config` times the keys of the input CSVs
with the tables dispatch reads.

For rows to ship to every user, tune with the legacy tuner too (it must know the family:
the legacy side of section 1), ship the rows in the legacy table, and regenerate the v2
copy with `convert_tables.py --update`.

`param_space_checks.py --check` compares v2's candidates with the legacy tuner's
generators, but only for the families its `_families()` lists: a new segment is not
checked until you add a `Family` there. Its known differences excuse only candidates
the legacy side lists and v2 does not; a candidate only v2 lists is always a failure. So
the legacy side of a new `Family` must rebuild your candidates independently (as
several families there already do; see that file's docstring). A v2-only family has no legacy
generator to compare with, and the check does not cover it.

---

## 8. Checks before you send the PR

CPU, no GPU needed: the unit tests and the gates (each must pass; outputs of the gates
must not change for keys your change does not mean to touch). The gates are
`differential`, `coverage_checks`, `key_checks`, `ranking_checks`, `snapshot`,
`build_checks`, `param_space_checks`, `row_params_checks` and `convert_tables`. The
gates hide the GPUs themselves. pytest runs the GPU tests too when a GPU is
visible; an empty `HIP_VISIBLE_DEVICES` hides them, so that only the CPU tests run and
the GPU tests skip:

```bash
HIP_VISIBLE_DEVICES= python -m pytest -q tests/test_moev2_*.py
for gate in differential coverage_checks key_checks ranking_checks snapshot \
    build_checks param_space_checks row_params_checks convert_tables; do
    python tests/moe_dispatch/$gate.py --check || echo "FAILED: $gate"
done
black aiter/moev2 tests/moe_dispatch tests/test_moev2_*.py
ruff check aiter/moev2 tests/moe_dispatch tests/test_moev2_*.py
```

What each gate guards:

| Gate | Fails when |
|---|---|
| `differential.py` | v2 and legacy dispatch a grid key differently (any path) |
| `snapshot.py` | legacy's dispatch decisions changed |
| `coverage_checks.py` | a key legacy runs has no v2 plan (unless in `known_declines.py`) or no path takes it (unless in `known_unclaimed.py`), a segment's `reach` is wrong, or its boundaries break the op chain's dependencies (`coverage.boundary_errors`) |
| `key_checks.py` | a key's problem does not round-trip to the legacy key, or v2's tuned-table lookup gives other cells than legacy's |
| `ranking_checks.py` | the ranking table breaks a rule, or `default_plan` of the pick differs from `resolve` |
| `build_checks.py` | building a shipped row's chosen candidates (`resolver.build`) differs from what `resolve` runs for the row |
| `convert_tables.py` | the converted tables under `aiter/configs/moev2/` differ from a fresh conversion of the legacy tables |
| `param_space_checks.py` | v2's candidates differ from the legacy tuner's (beyond the known differences) |
| `row_params_checks.py` | the counts of shipped rows whose choice is not one of the segment's candidates differ, in either direction, from `golden/row_params.json` |

GPU, on each arch the path claims:

```bash
python tests/moe_dispatch/gpu_differential.py --path <path>             # built-in cases
python tests/moe_dispatch/gpu_differential.py --path <path> --synth-table   # gfx942 CK rows
python tests/moe_dispatch/gpu_differential.py --path <path> --model-table all   # not in this PR yet
python tests/moe_dispatch/gpu_suites.py --path <path> --compare --log-dir /tmp/suites
```

`gpu_suites --compare` runs the path's op tests with `AITER_MOEV2=off` and with the path,
and fails where v2 fails and legacy passes.

---

## 9. Debugging

- **`AITER_MOE_EXPLAIN=1`**: per new problem, the problem, the feasible structures, each
  rejected segment with its reason (the first `Cap` field that rejects, or the boundary
  that does not match: `reads <buf>, gets <buf>`, or `reads <buf>, which no earlier
  segment produces`), and the choice.
- **Trying another plan**: a row in your own plan file pins the plan for one key
  (`AITER_MOEV2_TUNED_TABLE_MODE=override`). (Not in this PR yet: `AITER_MOE_FORCE`
  forces segments and params for every call, section 3.6b.)
- **"<segment> wrote [...]; its plan hands on [...]"** (under
  `AITER_MOEV2_CALL_CACHE=check`): the segment's `execute` stored other `run.values`
  kinds than its `produces` and `side_outputs` declare.
- **"no feasible plan"**: no chain of the path's segments covers the problem. Read the
  explain output: usually a `Cap` field, or a boundary your segment reads that nothing
  before it produces.
- **A shipped tuned row does not run**: `coverage_checks.py --check -v` lists each
  shipped row (of the frozen copy, section 4) that does not run, with why: discarded by
  a `check_row`, or declined. For a row of your own plan file, the warning
  "moev2 tuned plan ... not used" gives the reason (logged with or without
  `AITER_MOE_EXPLAIN`).
- **"metadata_fields sets [...], which boundaries set"**: your segment sets
  `fuse_quant`, `skip_inter_quant` or `output_aux`; derive them from `reads`/`produces`
  instead.
- **The resolver says the chosen kernels disagree** (`plan_mismatch`): two
  segments disagree on a `structure_params` value, such as `block_m`, or a `Buf` a
  segment reads with its chosen kernel (`reads_with`) does not match what the segment
  before it produces.
- **v2 declined the call** (it ran on legacy): `AITER_MOE_EXPLAIN=1` gives the
  reason. (Not in this PR yet: `aiter.moev2.paths.outcomes()` counts
  served / declined / unclaimed calls per path, and `AITER_MOEV2_TRACE=<file>` writes one
  JSON line per distinct outcome and call shape, from every process.)

---

## 10. Checklist

- [ ] Kernel wrapper under `aiter/ops/` (one copy, shared with legacy).
- [ ] Decided where it lands (section 1): legacy branch too, or v2-only with no shipped
      rows.
- [ ] `kernel_names.py`: family constant, pattern, parser, formatter, `FAMILIES`,
      `_FORMATTERS`, `parse`; names round-trip.
- [ ] Segment: `name`, `prefixes`, `covers`, `capabilities`, `reach`, `owns`, `reads`,
      `produces`, `build`; `side_outputs`, `check_row`, `fits_row`, `row_params`,
      `param_space` as needed; `Cap.facts` only with a fallback structure;
      `structure_params` if it fixes `block_m` or another boundary value;
      `default_params` only if ranked.
- [ ] Added to the path's `SEGMENTS` (or a new path with `claims` / `takes` / `ARCHS`).
- [ ] `reach` holds: `hibernating.py` entry for a hibernating segment.
- [ ] Dispatch unchanged for keys legacy serves (the CPU differential clean).
- [ ] `kernel_name_map.csv` row, once a legacy branch names the family.
- [ ] CPU unit tests that fail when the code they cover is broken; GPU test against the
      torch reference; GPU differential cases where legacy runs it too.
- [ ] CPU suite, the gates (section 8), black and ruff; GPU differential and suites on
      each arch.
