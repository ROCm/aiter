# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Path `comm_fused`: `CommFusedMoeRuntime.run` (`aiter.ops.comm_fused_moe_runtime`).

Claims the runtime calls whose `fused_moe` arguments, padded to the runner's token
bucket, the a8w4 path or another local path claims (`LOCAL_PATHS`), on any runner. A
Direct runner (one with a stage 2 destination) launches the call's own stage 2 into its
partial and reduce-scatters that. The Mega and Window runners are a8w4's stage 2: they
read the ordinary stage 2's arguments as an MXFP8 intermediate into MXFP4 w2
(`comm_fused_moe_host._stage2_args`), so for the other formats they raise (a bf16
intermediate has no `a2_scale`) or read the operands in another format, as they do
for the runtime. Runs them as the runtime does,
without `_fused_moe_impl` or `_stage2_override`: the padded call goes through the
claiming path's plan with the stage 2 replaced by `comm_fused.stage2_rs` over the
runtime's runner set. For a8w4 the plan is that of the cells of the bucket's legacy
comm_fused row in v2's tuned table when the row has the runtime's runner
(`tuned_table.comm_lookup`), else the padded call's own (its tuned row or the default),
as `_fused_moe_impl` resolves it for the runtime: a runner set built otherwise, a
runner other than the row's, a bucket whose padded call keys at another token count.
Any other call, a padded call its path declines, and one whose key resolves to a
whole-graph plan (legacy looks its row up again for the staged call and raises) go
back to the legacy runtime, before any collective.

`CommFusedTemplate` serves the tuned table's comm_fused rows to `MoeEngine`, whose
segment then owns the runner set (`prepare` creates it on the engine's
`GroupCoordinator`).
"""

import functools
import inspect
import logging
from dataclasses import dataclass, replace

import torch

from aiter import ActivationType, QuantType

from .. import api, paths
from ..dispatch import resolver, tuned_plans, tuned_table
from ..dispatch.plan import SegmentChoice
from ..engine import (
    LOCAL_SIDE_INPUTS,
    BucketPlan,
    LocalTemplate,
    _canonical,
    _fused_moe_defaults,
    bucket_range,
)
from ..execute import executor
from ..policy import quant_remap
from ..segments import comm_fused as stage2_rs
from ..segments.base import Params
from . import (
    a4w4,
    a8w4,
    a8w8_blockscale,
    a8w8_pt,
    a8w8_ptok,
    a16w4,
    a16w16,
    a16wi4,
    mxfp8,
)
from .local import call_facts, with_stage2

NAME = "comm_fused"
logger = logging.getLogger("aiter")
# The local paths of the `fused_moe_` calls the runtime runs besides a8w4's: their
# formats are disjoint, so at most one claims a call.
LOCAL_PATHS = (
    a8w8_pt,
    a16w16,
    a8w8_ptok,
    a8w8_blockscale,
    a4w4,
    a16w4,
    a16wi4,
    mxfp8,
)

# `CommFusedMoeRuntime.run` keyword arguments besides the `fused_moe` ones.
RUN_ARGS = (
    "shared_partial",
    "before_stage2",
    "before_stage2_for_rows",
    "before_shared_add",
    "stage2_stream",
    "reduce_scatter_sizes",
    "reuse_is_synchronized",
    "routes_may_be_missing",
)
COMM_FUSED_SIDE_INPUTS = frozenset(RUN_ARGS) - {"stage2_stream"}
# `fused_moe` parameters `_fused_moe_impl` does not take (the runtime raises TypeError).
NOT_IMPL_ARGS = frozenset(
    {
        "clamp_shared",
        "shared_expert_id",
        "shared_w1",
        "shared_w1_scale",
        "shared_w2",
        "shared_w2_scale",
    }
)


@functools.cache
def _api_names() -> frozenset:
    return frozenset(inspect.signature(api.fused_moe).parameters) - NOT_IMPL_ARGS


def _api_call(moe_args):
    """The `fused_moe` call of `_fused_moe_impl` arguments (enums decoded), or None
    when one is not an argument of both."""
    if not set(moe_args) <= _api_names():
        return None
    call = {**_fused_moe_defaults(), **moe_args}
    call["activation"] = ActivationType(call["activation"])
    call["quant_type"] = QuantType(call["quant_type"])
    if call["quant_type_a"] is not None:
        call["quant_type_a"] = QuantType(call["quant_type_a"])
    return call


def _padded_rows(runners, call):
    """The runner bucket the runtime pads the call to, or None when it raises."""
    sizes = call["reduce_scatter_sizes"]
    rows = int(call["moe_args"]["hidden_states"].shape[0])
    if sizes is not None:
        sizes = tuple(int(s) for s in sizes)
        if not sizes or any(s < 0 for s in sizes) or sum(sizes) != rows:
            return None
        rows = max(sizes) * len(sizes)
    bucket = stage2_rs.bucket_for(runners.configs, rows)
    return bucket if bucket >= rows else None


def _local_path(op):
    """The local path whose plan of the padded call `op` the runtime runs, or None:
    a8w4's, else the one of `LOCAL_PATHS` that claims `op`, on any runner."""
    if a8w4.claims(op):
        return a8w4
    return next((path for path in LOCAL_PATHS if path.claims(op)), None)


def claims(call) -> bool:
    fused_moe_call = _api_call(call["moe_args"])
    if fused_moe_call is None:
        return False
    bucket = _padded_rows(call["runtime"].runners, call)
    if bucket is None:
        return False
    topk_ids = fused_moe_call["topk_ids"]
    fused_moe_call["topk_ids"] = torch.empty(
        (bucket, topk_ids.shape[1]), dtype=topk_ids.dtype, device="meta"
    )
    op = api.op_call(fused_moe_call)
    return op is not None and _local_path(op) is not None


def _local_problem(op):
    """The a8w4 key of the `fused_moe` call `op`."""
    c = executor.prologue(op, quant_remap)
    args, kwargs, _ = api.dispatch_key(c, None, None)
    return api.problem_from_key(args, kwargs)


def _runtime_cells(runners, bucket, op):
    """The cells of v2's legacy comm_fused row of the call `op` padded to `bucket`
    when the row's runner is the runtime's at `bucket`, else None (the padded call's
    own plan, which the runtime pairs with its runner)."""
    from aiter.ops.flydsl.comm_fused_moe_host import get_gpu_model

    shape = getattr(runners, "shape", None)
    if shape is None:
        return None
    problem = _local_problem(op)
    if problem.shape.m != bucket:
        return None
    gpu_model = shape.gpu_model.lower() if shape.gpu_model else get_gpu_model() or ""
    row = tuned_table.comm_lookup(
        problem, shape.tp, shape.comm, shape.add_shared, gpu_model
    )
    if not isinstance(row, tuned_table.CommCells):
        return None
    config = stage2_rs.runner_config(row.runner, shape, bucket)
    return row.cells if config == runners.configs.get(bucket) else None


# `_adopted`'s segments by `id` of the runner set, kept with the set so that a
# reused id is not mistaken for it.
_ADOPTED: dict = {}


def _adopted(runners):
    """The segment over a runtime's runner set, one per set."""
    entry = _ADOPTED.get(id(runners))
    if entry is None or entry[0] is not runners:
        entry = _ADOPTED[id(runners)] = (
            runners,
            stage2_rs.CommFusedStage2.adopt(runners),
        )
    return entry[1]


def run_padded(segment, padded, fused, cells, local=None):
    """Run a call `prepare_call` padded through the plan of `local` (a
    `LocalDispatch`; None: a8w4's) of `cells` (a legacy comm_fused row's; None: the
    padded call's own) with `segment` as its stage 2, or DECLINED (before the reuse
    wait, nothing logged) when the path declines it or resolves it to a whole-graph
    plan, which legacy looks up again for the staged call before it raises."""
    local = a8w4.LOCAL if local is None else local
    op = api.op_call(padded)
    resolution = local.peek_call(op, cells=cells)
    if resolution is None or resolver.legacy_whole_graph(
        resolution.plan, resolution.metadata
    ):
        return paths.DECLINED
    stage2_rs.wait_for_reuse(fused)
    op["comm_fused"] = fused
    choice = SegmentChoice(
        segment, Params(runner=stage2_rs.runner_label(fused.runner.config))
    )
    out = local.run(op, stage2=choice, cells=cells)
    if out is paths.DECLINED:
        raise RuntimeError(f"{NAME}: the local path resolved this call, then declined")
    return stage2_rs.finish(fused, out)


def run_tuned(segment, padded, fused, resolution):
    """Run a call `prepare_call` padded through `resolution` (an a8w4 plan of its key)
    with `segment` as its stage 2, or DECLINED (before the reuse wait) where the call
    cannot run it (`LocalDispatch.call_declines`)."""
    op = api.op_call(padded)
    reason = a8w4.LOCAL.call_declines(op, resolution)
    if reason is not None:
        logger.warning(f"[fused_moe] moev2 {NAME}: the tuned plan declines: {reason}")
        return paths.DECLINED
    stage2_rs.wait_for_reuse(fused)
    op["comm_fused"] = fused
    c = executor.prologue(op, quant_remap)
    args, kwargs, q_dtype_a = api.dispatch_key(c, None, None)
    facts = call_facts(c)
    problem = replace(api.problem_from_key(args, kwargs), call=facts)
    choice = SegmentChoice(
        segment, Params(runner=stage2_rs.runner_label(fused.runner.config))
    )
    plan = with_stage2(resolver.for_call(problem, resolution), choice)
    out = executor.run(c, resolution.metadata, plan, q_dtype_a, facts=facts)
    return stage2_rs.finish(fused, out)


def run(call):
    runners = call["runtime"].runners
    padded, fused = stage2_rs.prepare_call(
        runners, _api_call(call["moe_args"]), **{k: call[k] for k in RUN_ARGS}
    )
    op = api.op_call(padded)
    path = _local_path(op)
    if path is None:
        return paths.DECLINED
    cells = _runtime_cells(runners, fused.bucket, op) if path is a8w4 else None
    return run_padded(_adopted(runners), padded, fused, cells, path.LOCAL)


# AITER_MOEV2=comm_fused until the TP8 differential passes.
PATH = paths.Path(NAME, claims, run, entry="comm_fused")
paths.register(PATH)


@dataclass
class CommFusedTemplate(LocalTemplate):
    """`CommFusedMoeRuntime` for `MoeEngine` (gfx950, TP; `comm=` the TP
    `GroupCoordinator`): `LocalTemplate`'s fields for the a8w4 call, plus `tp_size`
    (the group's ranks), `comm` ("ar" or "rs") and `add_shared`, which with the GPU
    model key the comm_fused rows, and `stage2_stream` (the runtime's
    argument). `side_inputs`: of `LOCAL_SIDE_INPUTS` and the `run` arguments
    (`COMM_FUSED_SIDE_INPUTS`: the shared partial or its producers, ragged sizes, the
    reuse and missing-route flags).

    A bucket's plan names the runner and a8w4 plan of each runner bucket its counts
    pad to; counts no runner takes are not served (`engine.supports`), as
    `CommFusedMoeRuntime.supports` says (with `reduce_scatter_sizes`, only that a runner
    bucket holds the count: the sizes pick the runner, and `run` raises as the runtime
    does). `capture()` warms up nothing: a warm-up would
    be a collective with a shared partial the caller owns.

    Every rank passes the same rows (the TP batch; with `reduce_scatter_sizes`, their
    sum), and `StepInfo` is that count: its `min_tokens_across_ranks` and
    `max_tokens_across_ranks` are equal, else `forward` refuses the step on every rank.
    The runner comes from the rank's own rows, and runners of different buckets use
    different peer-visible workspace, so unequal counts would pair incompatible
    collectives.

    The runner buckets are the tuned table's comm_fused rows of this geometry and GPU
    model (`tuned_table.comm_lookup`, the key of the call padded to the row's token
    count; none: KeyError, as legacy's winner table): a legacy row (the shipped ones,
    converted from `comm_fused_configs`) gives its bucket its runner with the a8w4 plan
    of its cells; a tuner row its runner with the row's a8w4 plan, built; an ordinary
    tuner row leaves its bucket unserved. A row is not used (logged) at a token count
    calls do not key at; a tuner row is not used, its bucket not served, when its
    runner or plan does not build or the runner's `sort_block_m` is not the plan's
    `block_m`, and none is when the runner set would not fit the flat-VA stride. The
    runner set is built over the rows' configs (the Window MXFP8 fallback applied).
    Each rank reads the table on its own; the engine's `prepare` fails on every rank
    unless all read the same table (its digest is in the agreement), and the segments'
    `prepare` unless all use the same rows.
    """

    tp_size: int = 1
    comm: str = "ar"
    add_shared: bool = True
    stage2_stream: object = None

    serves_parallel = True
    allowed_side_inputs = LOCAL_SIDE_INPUTS | COMM_FUSED_SIDE_INPUTS

    def __post_init__(self):
        super().__post_init__()
        self._segment = None
        self._tuned = {}  # runner bucket -> the tuner row's a8w4 Resolution
        self._cells = {}  # runner bucket -> the legacy row's cells

    def _local_problem(self, bucket):
        """The a8w4 key of a call padded to `bucket` tokens."""
        return _local_problem(api.op_call(self._meta_call(bucket)))

    def _file_rows(self, shape) -> dict:
        """`{token count: comm_fused row}` (`tuned_table.comm_lookup`'s): the tuned
        table's rows of this geometry, each the row of the call padded to it (rows at a
        count calls do not key at are not used, logged)."""
        from aiter.ops.flydsl.comm_fused_moe_host import get_gpu_model

        key = (self.tp_size, self.comm, self.add_shared, get_gpu_model() or "")
        rows = {}
        for m in tuned_table.comm_tokens(self._local_problem(1), *key):
            problem = self._local_problem(m)
            if problem.shape.m != m:
                logger.warning(
                    f"[fused_moe] moev2 tuned comm_fused row for M={m} not used: "
                    f"calls of {m} tokens key as M={problem.shape.m}"
                )
                continue
            row = tuned_table.comm_lookup(problem, *key)
            if row is not None:
                rows[m] = row
        return rows

    def _tuned_resolution(self, m, names, candidates):
        """The row's a8w4 plan for the call padded to `m`; raises ValueError when it
        does not build."""
        problem = self._local_problem(m)
        local = {k: v for k, v in candidates.items() if k != tuned_plans.RUNNER}
        plans, _ = resolver.feasible_plans(problem, a8w4.SEGMENTS)
        structure = next(
            (s for s in plans if tuple(x.name for x in s) == tuple(names)), None
        )
        if structure is None:
            raise ValueError("its plan's structure is not feasible")
        built = resolver.build(problem, structure, local)
        if built.plan is None:
            raise ValueError(f"its plan does not build: {built.declined}")
        return built

    def _tuned_runner(self, shape, m, names, candidates):
        """`(runner config, a8w4 Resolution)` of the tuned table's runner row at `m`;
        raises with the reason it cannot be used."""
        config = stage2_rs.runner_config(candidates[tuned_plans.RUNNER], shape, m)
        resolution = self._tuned_resolution(m, names, candidates)
        sort_block_m = getattr(config, "sort_block_m", None)
        if sort_block_m is not None and sort_block_m != resolution.metadata.block_m:
            raise ValueError(
                f"the runner's sort_block_m={sort_block_m} is not its plan's "
                f"block_m={resolution.metadata.block_m}"
            )
        return config, resolution

    def _stage2(self):
        if self._segment is None:
            from aiter.ops.flydsl.comm_fused_moe_host import comm_fused_shape

            from ..shapes import get_inter_dim

            experts, model_dim, inter_dim = get_inter_dim(
                tuple(self.weights.w1.shape), tuple(self.weights.w2.shape)
            )
            shape = comm_fused_shape(
                tp_size=self.tp_size,
                model_dim=model_dim,
                inter_dim=inter_dim,
                experts=experts,
                topk=self.topk,
                comm=self.comm,
                add_shared=self.add_shared,
            )
            rows = self._file_rows(shape)
            configs = self._configs(shape, rows)
            if not configs:
                raise KeyError(f"unsupported comm_fused shape {shape}")
            self._segment = stage2_rs.CommFusedStage2(
                configs,
                shape=shape,
                rows=tuple(
                    (m, tuned_table.comm_row_text(row))
                    for m, row in sorted(rows.items())
                ),
            )
        return self._segment

    def _configs(self, shape, rows):
        """The runner config per bucket of the tuned table's `rows`, their plans into
        `_cells` (a legacy row's cells) and `_tuned` (a tuner row's plan, built)."""
        from aiter.ops.flydsl.comm_fused_moe_host import (
            FLAT_VA_RANK_STRIDE,
            runner_arena_bytes,
        )

        configs = {}
        for m, row in rows.items():
            if isinstance(row, tuned_table.CommCells):
                op = self._claimed_op(m)
                if a8w4.LOCAL.resolve_call(op, cells=row.cells) is None:
                    logger.warning(
                        f"[fused_moe] moev2 comm_fused row for M={m} not used, its "
                        "bucket not served: the a8w4 path declines its cells"
                    )
                    continue
                configs[m] = stage2_rs.runner_config(row.runner, shape, m)
                self._cells[m] = row.cells
                continue
            names, candidates = row
            if tuned_plans.RUNNER not in candidates:
                continue
            try:
                config, resolution = self._tuned_runner(shape, m, names, candidates)
            except Exception as error:  # noqa: BLE001 - the row is not used
                logger.warning(
                    f"[fused_moe] moev2 tuned comm_fused row for M={m} not used, its "
                    f"bucket not served: {type(error).__name__}: {error}"
                )
                continue
            configs[m] = config
            self._tuned[m] = resolution
        if self._tuned:
            arena = runner_arena_bytes(configs)
            if arena > FLAT_VA_RANK_STRIDE:
                logger.warning(
                    "[fused_moe] moev2 tuned comm_fused rows not used, their buckets "
                    f"not served: the runner set needs {arena} bytes per rank, over "
                    f"the flat-VA stride {FLAT_VA_RANK_STRIDE}"
                )
                for m in self._tuned:
                    del configs[m]
                self._tuned.clear()
        return configs

    def resolve(self, bucket: int, graph_capture: bool) -> BucketPlan:
        segment = self._stage2()
        configs = segment.configs
        lowest, highest = bucket_range(bucket)
        # The runner bucket of a count changes only past `bucket` and past each runner
        # bucket in the range (the top tier pads to the smallest runner that holds it).
        counts = {lowest}
        for m in (bucket, *configs):
            if m >= lowest and (highest is None or m < highest):
                counts.update((m, m + 1))
        if highest is not None:
            counts.add(highest)
        parts = []  # [first count, runner bucket or None, description, identity]
        for m in sorted(counts):
            runner_bucket = stage2_rs.bucket_for(configs, m)
            if runner_bucket < m or runner_bucket not in configs:
                runner_bucket = None
            if parts and parts[-1][1] == runner_bucket:
                continue
            parts.append([m, runner_bucket, *self._describe(segment, runner_bucket)])
        if len(parts) == 1:
            description, identity = parts[0][2:]
        else:
            ends = [first - 1 for first, *_ in parts[1:]] + [highest]
            labels = [
                (
                    f"{first}+ tokens"
                    if end is None
                    else f"{first} tokens" if end == first else f"{first}-{end} tokens"
                )
                for (first, *_), end in zip(parts, ends)
            ]
            description = "; ".join(f"{lb}: {p[2]}" for lb, p in zip(labels, parts))
            identity = "; ".join(f"{lb}: {p[3]}" for lb, p in zip(labels, parts))
        return BucketPlan(
            bucket,
            description,
            self._run,
            identity=identity,
            stateful=(segment,),
            side_inputs=self.side_inputs,
            output_lifetime=segment.output_lifetime,
            supports=functools.partial(
                stage2_rs.supports,
                configs,
                ragged="reduce_scatter_sizes" in self.side_inputs,
            ),
            equal_tokens=True,
        )

    def _claimed_op(self, bucket):
        """The `fused_moe` call padded to `bucket`; NotImplementedError where the a8w4
        path does not claim it."""
        op = api.op_call(self._meta_call(bucket))
        if op is None:
            reason = "not a fused_moe_ call"
        elif op["deterministic"]:
            reason = "deterministic=True"
        else:
            reason = a8w4.why_not(op)
        if reason is not None:
            raise NotImplementedError(
                f"{NAME}: the a8w4 path does not claim the {bucket}-token call: "
                f"{reason}"
            )
        return op

    def _describe(self, segment, runner_bucket) -> tuple:
        """`(description, identity)` of the plan of a runner bucket."""
        if runner_bucket is None:
            return "not served (no comm_fused runner)", "not served"
        op = self._claimed_op(runner_bucket)
        resolution = self._tuned.get(runner_bucket) or a8w4.LOCAL.resolve_call(
            op, cells=self._cells[runner_bucket]
        )
        if resolution is None or resolution.plan is None:
            raise NotImplementedError(
                f"{NAME}: the a8w4 path declines the {runner_bucket}-token call"
            )
        config = segment.configs[runner_bucket]
        choice = SegmentChoice(segment, Params(runner=stage2_rs.runner_label(config)))
        plan = with_stage2(resolution.plan, choice)
        return (
            f"{NAME} M={runner_bucket}: {plan.describe()}",
            f"{_canonical(resolution.metadata)}; {_canonical(config)}",
        )

    def _run(self, x, topk_ids, topk_weights, weights, side, hints, out):
        local = {k: v for k, v in side.items() if k in LOCAL_SIDE_INPUTS}
        run_args = {k: v for k, v in side.items() if k not in LOCAL_SIDE_INPUTS}
        segment = self._stage2()
        padded, fused = stage2_rs.prepare_call(
            segment.runners,
            self._call(x, topk_ids, topk_weights, weights, local, None),
            stage2_stream=self.stage2_stream,
            **run_args,
        )
        tuned = self._tuned.get(fused.bucket)
        if tuned is not None:
            result = run_tuned(segment, padded, fused, tuned)
        else:
            result = run_padded(segment, padded, fused, self._cells[fused.bucket])
        if result is paths.DECLINED:
            raise RuntimeError(f"{NAME}: the a8w4 path declined a prepared bucket")
        return result
