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
- **reach** (ranked, tuned, hibernating): how dispatch gets to a segment without a
  tuned row. `base.Segment`, `base.REACHES`; hibernating segments are tested by
  `tests/moe_dispatch/hibernating.py`.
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
- **default ranking**, **entry**, **region**: what runs without a tuned row.
  `ranking.Entry`, `ranking.Region`; the table is `ranking_table.py`.
- **call plan**: the plan for a call's facts, as the call runs it.
  `local.LocalDispatch.call_plan`, `resolver.for_call`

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
- **whole graph**: a tuned row's implementation of the whole chain as one segment.
  `whole_graph.WholeGraph`
- **coverage**: per taken problem, a plan, a gap, a legacy region, a declined row or a
  raise. `coverage.KINDS`
