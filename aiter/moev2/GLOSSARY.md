# MoE v2 glossary

An index, not the definitions: each term has a one-line gist and the symbol whose
docstring defines it. Point at symbols, never at line numbers, and qualify them by
their module (`base.Cap`, not `Cap`): `tests/test_moev2_doc_refs.py` checks that every
qualified name and file here, in the README, in `docs/moev2_add_a_moe_kernel.md` and in
the moev2 docstrings and comments still exists.

## The problem

- **problem**: what one call must compute (formats, shapes, flags, never tensors).
  `problem.MoeProblem`
- **key field**, **feature**, **extra**, **call fact**: the four kinds of problem
  field, how a capability matches each and where each counts. `problem.MoeProblem`;
  the vocabularies are `problem.FEATURES`, `base.LAUNCH_EXTRAS` and `problem.CallFacts`.
- **legacy key**: the legacy `get_2stage_cfgs` key a problem round-trips.
  `problem.MoeProblem.legacy_key`
- **call signature**: what v2's decision for a call reads, the call cache's key.
  `call_cache.signature`; the cached decision is `call_cache.Entry`, the state it
  reads besides the call `call_cache.STATE`.

## The op chain and its boundaries

- **op**, **op chain**: sort, activation quant, GEMM1, activation, intermediate quant,
  GEMM2, reduce. `dispatch.ops.Op`, `ops.chain`
- **Buf**, **kind**, **rows**, **scales**, **pad**: a boundary between segments and
  its format. `buf.Buf`, `buf.KINDS`, `buf.ROWS`, `buf.SCALES`
- **primary output**, **side output**, **internal output**, **reads**: what a segment
  hands on and takes. The `dispatch/ops.py` module docstring; checked by
  `ops.span_errors` and `coverage.boundary_errors`.

## Segments

- **segment**: a thin adapter over one kernel family covering a span of the op chain.
  `base.Segment`
- **covers**, **span**: the `(first, last)` ops a segment implements. `base.Segment`
- **family**: the kernel-name prefix a segment's tuned rows carry.
  `kernel_names.FAMILIES`, `base.Segment.owns`
- **capability**: one combination of problem fields a segment supports. `base.Cap`
- **reach** (ranked, tuned, hibernating, ahead, deterministic): how dispatch gets to a
  segment without a tuned row. `base.Segment`, `base.REACHES`; hibernating segments
  are tested by `tests/moe_dispatch/hibernating.py`.
- **deterministic mode**: `deterministic=True`, a fixed batch-invariant pipeline legacy
  `_fused_moe_impl` runs ahead of its dispatch (bf16 and FP8 on gfx942, MXFP4 on
  gfx950); the call fact `CallFacts.deterministic`, run without the key's lookup.
  `segments/deterministic.py`, `LocalDispatch._deterministic`
- **structure parameter**: a parameter every segment of a plan must agree on (sort
  `block_m`). `base.Segment`, `plan.MoePlan.params`
- **fits**, **check**, **decline** a row: a structure cannot run a row another may; the
  row is discarded as legacy discards it; the row goes back to legacy.
  `base.Segment.fits_row`, `base.Segment.check_row`, `base.Segment.declines_row`

## Plans and resolution

- **plan**, **structure**: the segments covering the op chain with their parameters;
  the segment tuple alone. `plan.MoePlan`, `plan.SegmentChoice`,
  `resolver.feasible_plans`
- **source**: where a plan came from. `plan.SOURCES`
- **resolution**: a plan with its metadata and legacy log lines, or a decline.
  `resolver.Resolution`, `resolver.resolve`
- **tuned row**: the tuned-table row a problem's key finds. `tuned_table.lookup`;
  `resolver.match_row` picks the structure that runs it.
- **plan file**, **cells**: v2's tuned-table format, one row per (key, path) with the
  structure and each tunable segment's candidate; the values dispatch reads from it.
  `tuned_plans.COLUMNS`, `resolver.candidate_row`; a TP row adds
  `tuned_plans.PARALLEL_COLUMNS` (`tuned_table.comm_lookup`).
- **converted table**, **user table**, **mode**: the shipped legacy tables converted to
  plan files under `aiter/configs/moev2/`; the user's `AITER_MOEV2_TUNED_TABLE`, which
  replaces, overrides or extends them. `convert.convert_table`,
  `convert.shipped_sources`, `envs.TUNED_TABLE_MODES`
- **power copy**: legacy's power tables (`aiter/configs/power_configs/`) converted for
  this machine, which v2 lays over the shipped tables under AITER_SELECT=power: a power
  row replaces the shipped rows of its shape and `_tag`. `power.convert`,
  `tuned_table._power_layer`
- **model key**, **model overlay**: the model `AITER_CONFIGS.set_model_key` names, and
  its tables under `aiter/configs/model_configs/models/<key>/`, which legacy and v2 (its
  converted copy) lay over the shipped tables while the key is set: an overlay row
  replaces the shipped rows of its shape and comes first, power rows go over both.
  `tuned_table.model_key`, `tuned_table._model_layer`
- **activation clamp**: the value an activation's inputs are clamped at
  (`ActSpec.swiglu_limit`, None for none), read from the caller's `swiglu_limit` once at
  the entry: SiLU clamps at a positive finite value (None, 0, inf: none); Swiglu at 7.0
  for None and 0, none for inf, else the value; other activations and g1u0 calls have
  none. Which segments apply it is a capability. `moe_limits.activation_clamp`,
  `base.Cap.clamps`
- **clamped SiLU**, **swiglu_limit table**: a SiLU call of a per-tensor, per-token or
  1x128 fp8 quant type with a clamp; the tuned rows of such calls, one table per limit,
  which it reads before the main table. `tuned_table.limit_lookup`
- **plan mismatch**, **boundary flags**: a plan whose segments disagree once their
  kernels are chosen; the metadata flags its boundaries set.
  `resolver.plan_mismatch`, `resolver.boundary_flags`, `base.Segment.reads_with`
- **default ranking**, **entry**, **region**: what runs without a tuned row.
  `ranking.Entry`, `ranking.Region`; the table is `ranking_table.py`.
- **call plan**: the plan for a call's facts, as the call runs it.
  `local.LocalDispatch.call_plan`, `resolver.for_call`

## Tuning

- **candidate**, **param space**, **default params**: a tunable segment's `Params`
  for one problem; all the candidates the tuner may try; what a ranked segment runs at
  without a tuned row. `base.Segment.param_space`, `base.Segment.default_params`,
  `resolver.tunable`
- **build**, **default plan**: the plan of chosen candidates on a structure; a
  structure at its default params. `resolver.build`, `resolver.default_plan`
- **two-level search**: per structure, each segment's candidates timed in context, then
  the fastest combinations end to end. `search.tune`, `candidates.structures`; for a
  TP call with its collective `comm_search.tune`.
- **regret**, **refit report**: the time of the ranking's pick at its default params
  over the fastest measured for a key; the report of it per ranking entry.
  `refit_ranking.regret`, `refit_ranking.report`

## Execution

- **run**: one call's walk through its plan; `run.values` holds the boundary values by
  kind, `run.facts` the call facts. `executor.Run`
- **metadata**: what the stages launch with. `metadata.MOEMetadata`
- **check mode**: `AITER_MOEV2_CALL_CACHE=check`, each cache hit decided afresh and each
  segment's writes checked. `call_cache.check`, `executor.Run`

## Migration (removed with the legacy code)

- **path**, **entry**, **claim**, **graduated**, **declined**: the unit that moves from
  legacy to v2. `paths.Path`, `paths.ENTRIES`, `paths.route_to_v2`, `paths.DECLINED`
- **why_not**, **takes**: a local path's refusal reasons and the problems it runs.
  `local.why_not`, `migration/local.py`
- **whole graph**: an implementation of the whole chain as one segment, which legacy
  runs ahead of its dispatch. `full_impl.FullImpl`; a chain of segments legacy runs as
  one whole graph (the gfx942 FlyDSL pipelines, the gfx942 FlyDSL FP8 block-scale one)
  says so: `base.Segment.legacy_whole_graph`
- **ahead of dispatch**: a segment legacy `_fused_moe_impl` runs without a tuned
  lookup, before its dispatch from call facts or as the first branch of
  `get_2stage_cfgs`: no tuned row is read and no lookup logged for the call.
  `Segment.ahead_of_dispatch`, `small_m.SmallMBf16`, `nvfp4.moe`
- **coverage**: per taken problem, a plan, a gap, a legacy region, a declined row or a
  raise. `coverage.KINDS`
- **staged call**: a call of the public two-stage API's `fused_moe_prepare_stage2`
  (entry `stage2`), the `fused_moe_` call it makes with its `config_shape`; a local
  path runs it with its stage 2 handed back (`MoeStage2Inputs`) for
  `fused_moe_run_stage2`. `staged.staged_call`, `paths.Path.staged`,
  `local.LocalDispatch.run_staged`, `staged.StagedStage2`
