# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""`MoeEngine`: one object per MoE layer geometry, shared by every layer of it.

`fused_moe` runs one call. An engine is created for a geometry (everything but the token
count and the weights), resolves a plan per token bucket in `prepare()`, checks that every
rank of its communicator resolved the same plans, and then runs any layer of that
geometry: `forward` takes the layer's weights (`MoeWeights`) on every call. It is the
entry point for structures that keep state or communicate; for local (single-GPU) MoE it
is an alternative to `fused_moe`.

Lifecycle: CREATED, `prepare()`, PREPARED, `capture()`, READY, `forward()`, ACTIVE, and
`release()` to RELEASED. Without captured buckets (`capture_max_tokens=0`) `prepare()`
ends in READY. A failed `health()` check, or a `capture()` or `reset()` that raises,
moves the engine to FAILED, where it refuses every call but `abort()`. `prepare()`,
`capture()`, `health()`, `reset()` and `release()` are collective on the engine's
communicator, and in each but `release()` a failure on one rank is a failure on every
rank; `abort()` never communicates, so a rank can tear down after a peer died. A
template's stateful segments serve one engine at a time: from its `prepare()` to its
`release()` or `abort()`, another engine of the template cannot prepare. An engine
dropped without either leaves its segments as they are to the next engine, which in
EP/TP every rank must have done alike (`prepare()` refuses otherwise).

Where the plans come from is the engine's template, a `PlanSource`. `LocalTemplate` is
the source of local MoE during the migration: each bucket is resolved through the paths
`aiter.moev2.api.fused_moe` uses, and `forward` calls `fused_moe` itself, so the kernels,
arguments and log lines are those of the functional API. Its per-call steps (the
activation format from the token count, the inline-sort fallback, the lookup after
sorting) stay per call; `prepare()` resolves what they pick for every count of a
bucket (`LocalTemplate.resolve`), so a bucket can hold one plan per activation format.
`migration.comm_fused.CommFusedTemplate` is the source of `CommFusedMoeRuntime`'s plans
(TP); some token counts have no plan there, which `supports` tells the caller.
"""

from __future__ import annotations

import contextlib
import dataclasses
import enum
import functools
import hashlib
import inspect
import json
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import torch

from .segments.base import MemoryNeed
from .shapes import _PADDED_M_TIERS, get_padded_M


def buckets(max_tokens: int) -> tuple:
    """The token buckets of counts 1 to `max_tokens`: the `get_padded_M` values."""
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be at least 1, got {max_tokens}")
    top = get_padded_M(max_tokens)
    out = []
    b = 1
    while b <= top and b < _PADDED_M_TIERS[0]:
        out.append(b)
        b *= 2
    out += [tier for tier in _PADDED_M_TIERS if tier <= top]
    return tuple(out)


def bucket_of(tokens: int) -> int:
    """The bucket a call of `tokens` tokens runs in (0 tokens: bucket 1)."""
    return get_padded_M(tokens)


def bucket_range(bucket: int) -> tuple:
    """`(lowest, highest)` token count of `bucket` (counts 1 and up; highest None for
    the top tier)."""
    if bucket == _PADDED_M_TIERS[-1]:
        return bucket, None
    if bucket in _PADDED_M_TIERS:
        below = _PADDED_M_TIERS.index(bucket)
        lowest = _PADDED_M_TIERS[below - 1] if below else bucket // 2
        return lowest + 1, _PADDED_M_TIERS[below + 1] - 1
    return (bucket // 2 + 1 if bucket > 1 else 1), bucket


@dataclass(frozen=True)
class StepInfo:
    """Per-step values every rank agrees on. `max_tokens_across_ranks` picks the bucket
    in EP and TP, so every rank runs the same plan. `min_tokens_across_ranks`: the
    fewest tokens of any rank, from the same count exchange; a plan that needs the same
    count on every rank (`BucketPlan.equal_tokens`) requires it in EP/TP, and every rank
    refuses a step whose minimum is not its maximum (None: not exchanged)."""

    max_tokens_across_ranks: int
    min_tokens_across_ranks: int | None = None


@dataclass
class MoeWeights:
    """One layer's weights, owned by the caller, in the layout the engine requires
    (`MoeEngine.weight_layout()`); the layout tags `fused_moe` reads (`is_shuffled`,
    `gate_up_interleave`) stay on the tensors."""

    w1: torch.Tensor
    w2: torch.Tensor
    w1_scale: torch.Tensor | None = None
    w2_scale: torch.Tensor | None = None
    bias1: torch.Tensor | None = None
    bias2: torch.Tensor | None = None


@dataclass(frozen=True)
class EngineContext:
    """What the engine hands to the stateful segments of its plans (`prepare`)."""

    comm: object | None  # as passed to `create`: a torch group or a GroupCoordinator
    rank: int
    world_size: int
    device: torch.device | None
    memory_budget: int | None  # bytes per rank the engine may use; None: no limit
    process_group: object | None = None  # the engine's own collectives; None: `comm`


@dataclass(frozen=True)
class Health:
    """`MoeEngine.health()`: `ok`, or the reasons it is not (in EP/TP, each prefixed
    with its rank)."""

    ok: bool
    reasons: tuple = ()


class EngineState(enum.Enum):
    """An engine's lifecycle: CREATED; `prepare()` gives PREPARED, or READY when no
    bucket is captured; `capture()` gives READY; `forward()` ACTIVE; a failure
    FAILED (only `abort()` is allowed then); `release()` or `abort()` RELEASED."""

    CREATED = "created"
    PREPARED = "prepared"
    READY = "ready"
    ACTIVE = "active"
    FAILED = "failed"
    RELEASED = "released"


class EngineStateError(RuntimeError):
    """A call the engine's current state does not allow."""


class PlanDisagreement(RuntimeError):
    """The ranks of the communicator resolved different plans."""


class MemoryBudgetExceeded(RuntimeError):
    """The stateful segments of the plans need more than `memory_budget`."""


class PeerError(RuntimeError):
    """`capture()` or `reset()` raised on another rank (that rank raises its own
    error)."""


class PeerPrepareError(PeerError):
    """A stateful segment's `prepare` raised on another rank (that rank raises its own
    error)."""


# The engine each stateful segment is prepared for, until it releases or aborts it.
_HOLDERS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _holder(segment):
    ref = _HOLDERS.get(segment)
    return None if ref is None else ref()


def _abort_quietly(segment) -> None:
    """`segment.abort()` while a prepare error is raised: an abort error never
    replaces it."""
    with contextlib.suppress(Exception):
        segment.abort()


@dataclass(frozen=True)
class BucketPlan:
    """What a `PlanSource` resolves for one bucket.

    `description`: the plan as text, shown by `explain`; `identity`: what else tells
    two plans apart (e.g. every kernel argument), the same in every process that
    resolves the same plan. Both are hashed for the agreement check, with the side
    inputs (`identity` need not repeat them). `run(x, topk_ids,
    topk_weights, weights, side_inputs, hints, out)`: runs a call; with `out` and
    `output_lifetime="caller"` it writes the result there. `warmup()`: runs the bucket
    once before graph capture (None: nothing to warm up). `stateful`: the stateful
    segments of the plan, whose lifecycle (and `workspace_bytes`) the engine drives;
    told apart by identity (they must be hashable and weak-referenceable).
    `side_inputs`: the names `forward` must pass; `optional_side_inputs`: the names it
    may pass; `hints`: the hints the plan can use. `supports(tokens)`: whether `run`
    serves that count of the bucket (None: every one); `supports_optional(tokens,
    names)`: whether it serves it with those optional side inputs (None: always);
    `forward` refuses the others. `equal_tokens`: every rank must pass the agreed count,
    as the plan's collective takes the same rows on every rank; in EP/TP `forward`
    needs `StepInfo.min_tokens_across_ranks` equal to its maximum, so an unequal step is
    refused on every rank, not only on the ranks below the maximum. A result
    may be a tuple whose first element is the output (e.g. a fused tail's).
    """

    bucket: int
    description: str
    run: Callable
    identity: str = ""
    warmup: Callable | None = None
    stateful: tuple = ()
    side_inputs: frozenset = frozenset()
    optional_side_inputs: frozenset = frozenset()
    hints: frozenset = frozenset()
    output_lifetime: str = "caller"
    zero_tokens_ok: bool = True
    graph_capturable: bool = True
    supports: Callable | None = None
    supports_optional: Callable | None = None
    equal_tokens: bool = False


class PlanSource:
    """Where an engine's plans come from (its template).

    `resolve(bucket, graph_capture)`: the `BucketPlan` of a bucket, or raise
    NotImplementedError with the reason. `digests()`: names and digests of the data the
    plans come from (the tuned table, `AITER_MOEV2_TUNED_TABLE`'s included), part of
    the agreement check.
    `check_weights(w)`: raise ValueError if `w` is not in the layout the plans were
    resolved for.
    `weight_layout()`: that layout. `serves_parallel`: whether its plans implement a
    `ParallelSpec` (their segments communicate); a source that does not runs only
    engines without one.
    """

    serves_parallel = False

    def resolve(self, bucket: int, graph_capture: bool) -> BucketPlan:
        raise NotImplementedError(type(self).__name__)

    def digests(self) -> dict:
        return {}

    def check_weights(self, weights: MoeWeights) -> None:
        return None

    def weight_layout(self):
        return None


def _aiter_version() -> str:
    try:
        from aiter._version import __version__
    except ImportError:
        return "unknown"
    return __version__


class MoeEngine:
    """See the module docstring; create one with `MoeEngine.create`."""

    def __init__(
        self,
        template: PlanSource,
        ctx: EngineContext,
        parallel,
        max_tokens: int,
        capture_max_tokens: int,
    ):
        self.template = template
        self.ctx = ctx
        self.parallel = parallel
        self.max_tokens = max_tokens
        self.capture_max_tokens = min(capture_max_tokens, max_tokens)
        self.buckets = buckets(max_tokens)
        self.captured = frozenset(
            b
            for b in self.buckets
            if self.capture_max_tokens and b <= bucket_of(self.capture_max_tokens)
        )
        self._state = EngineState.CREATED
        self._plans: dict = {}
        self._stateful: tuple = ()
        self._record: dict | None = None
        self._memory = MemoryNeed()
        self._failure: tuple = ()

    @classmethod
    def create(
        cls,
        template: PlanSource,
        *,
        max_tokens: int,
        parallel=None,
        comm=None,
        capture_max_tokens: int = 0,
        memory_budget: int | None = None,
        device: torch.device | None = None,
    ) -> MoeEngine:
        """An engine for `template` (a `PlanSource`, e.g. `LocalTemplate`).

        `parallel`: the problem's `ParallelSpec` (None: local); EP and TP need `comm`, the
        group the plans run on and agree over: a torch process group, or an aiter
        `GroupCoordinator` (the engine agrees over its gloo `cpu_group` and takes its
        `device` when `device` is None; the segments get the coordinator). Its
        `input_replication` must be 1: with TP inside each DP group, the caller splits
        the group's tokens first (vLLM's sequence-parallel MoE).
        `memory_budget`: bytes per rank the stateful segments may use (device and
        symmetric heap together); `prepare()` raises `MemoryBudgetExceeded` above
        it. `max_tokens`: the largest token count
        `forward` takes (in EP/TP, the largest `StepInfo.max_tokens_across_ranks`).
        The buckets of counts up to `capture_max_tokens` are resolved for graph capture
        and warmed up by `capture()` (`captured`).
        """
        if parallel is not None and not template.serves_parallel:
            raise ValueError(
                f"{type(template).__name__} plans run no communication; it serves "
                "engines without a ParallelSpec"
            )
        if parallel is not None and parallel.input_replication != 1:
            raise ValueError(
                f"ParallelSpec.input_replication={parallel.input_replication}: no plan "
                "takes groups of ranks holding the same tokens (TP inside each DP "
                "group); split those tokens first (each rank passes its own rows, as "
                "vLLM's sequence-parallel MoE) and pass 1"
            )
        if parallel is not None and comm is None:
            raise ValueError("a ParallelSpec needs the group it runs on: pass comm=")
        rank, world_size, process_group = 0, 1, None
        if comm is not None and hasattr(comm, "cpu_group"):
            rank, world_size = int(comm.rank_in_group), int(comm.world_size)
            process_group = comm.cpu_group
            if device is None:
                device = getattr(comm, "device", None)
        elif comm is not None:
            import torch.distributed as dist

            rank = dist.get_rank(comm)
            world_size = dist.get_world_size(comm)
        if parallel is not None and parallel.world_size != world_size:
            raise ValueError(
                f"ParallelSpec.world_size={parallel.world_size}, but the group has "
                f"{world_size} ranks"
            )
        if capture_max_tokens < 0:
            raise ValueError(
                f"capture_max_tokens must be >= 0, got {capture_max_tokens}"
            )
        ctx = EngineContext(
            comm, rank, world_size, device, memory_budget, process_group
        )
        return cls(template, ctx, parallel, max_tokens, capture_max_tokens)

    @property
    def state(self) -> EngineState:
        return self._state

    @property
    def plan_hash(self) -> str:
        """The digest of the prepared plans every rank agreed on."""
        self._require("plan_hash", *_PREPARED_STATES, EngineState.FAILED)
        text = json.dumps(self._record, sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()

    def explain(self) -> str:
        """The prepared plan of each bucket, one line each."""
        self._require("explain", *_PREPARED_STATES, EngineState.FAILED)
        return "\n".join(
            f"bucket {b}{' (captured)' if b in self.captured else ''}: "
            f"{plan.description}"
            for b, plan in self._plans.items()
        )

    def weight_layout(self):
        """The weight layout `forward` expects (`MoeWeights` must be in it)."""
        return self.template.weight_layout()

    def supports(self, tokens: int, side_inputs=()) -> bool:
        """Whether `forward` serves `tokens` (in EP/TP, the agreed count) with these
        `side_inputs` names among its optional ones (e.g. a fused tail's)."""
        self._require("supports", *_PREPARED_STATES)
        if tokens > self.max_tokens:
            return False
        plan = self._plans[bucket_of(tokens)]
        names = frozenset(
            (side_inputs,) if isinstance(side_inputs, str) else side_inputs or ()
        )
        if names - plan.side_inputs - plan.optional_side_inputs:
            return False
        if plan.supports is not None and not plan.supports(tokens):
            return False
        optional = names & plan.optional_side_inputs
        if optional and plan.supports_optional is not None:
            return bool(plan.supports_optional(tokens, optional))
        return True

    def memory(self) -> MemoryNeed:
        """Bytes per rank of the prepared stateful segments, each instance once."""
        self._require("memory", *_PREPARED_STATES, EngineState.FAILED)
        return self._memory

    # Lifecycle.

    def prepare(self) -> None:
        """Resolve a plan per bucket, check that every rank has the same plans, then
        prepare the stateful segments (compile, allocate; may be collective). Their
        memory (`memory()`) is checked against `memory_budget` before any allocates. A
        segment whose `prepare` raises on some ranks raises on all (the others:
        `PeerPrepareError`); that segment and the ones prepared until then are aborted
        and the engine stays CREATED. A stateful segment another engine holds (prepared
        and not released or aborted), or whose `check_context` refuses the engine's
        context on any rank, is refused before any is prepared. The engine's
        `device` must be the current CUDA device from here on: segments build and
        launch on the current device and stream."""
        self._require("prepare", EngineState.CREATED)
        try:
            device = self.ctx.device
            if (
                device is not None
                and device.type == "cuda"
                and device.index is not None
                and device.index != torch.cuda.current_device()
            ):
                raise ValueError(
                    f"the engine's device is {device}, but the current device is "
                    f"cuda:{torch.cuda.current_device()}; make {device} current "
                    "(torch.cuda.set_device) before prepare() and forward()"
                )
            plans = self._resolve_buckets()
            stateful = []
            for plan in plans.values():
                for segment in plan.stateful:
                    if all(segment is not s for s in stateful):
                        stateful.append(segment)
            held = [s.name for s in stateful if _holder(s) not in (None, self)]
            if held:
                raise RuntimeError(
                    f"{', '.join(held)}: prepared for another engine of this template, "
                    "which has not released it; release that engine first, or give "
                    "this one a template of its own"
                )
            dropped = [s.name for s in stateful if s in _HOLDERS and _holder(s) is None]
            for segment in stateful:
                segment.check_context(self.ctx)
            needs = [s.workspace_bytes() for s in stateful]
            memory = sum(needs, MemoryNeed())
            record = {
                "aiter": _aiter_version(),
                "digests": dict(self.template.digests()),
                "buckets": [
                    [
                        b,
                        b in self.captured,
                        plan.description,
                        plan.identity,
                        _side_inputs(plan),
                    ]
                    for b, plan in plans.items()
                ],
                "stateful": [s.name for s in stateful],
                "memory": [memory.device, memory.symmetric],
                "memory_budget": self.ctx.memory_budget,
            }
        except Exception as exc:
            if self._collective():
                # The peers wait in the all-gather: tell them, then raise here.
                self._gather({"error": f"{type(exc).__name__}: {exc}"})
            raise
        if self._collective():
            _check_agreement(
                self._gather({**record, "held_by_a_dropped_engine": dropped})
            )
        budget = self.ctx.memory_budget
        if budget is not None and memory.total > budget:
            raise MemoryBudgetExceeded(
                f"the stateful segments need {memory.total} bytes per rank "
                f"({memory.device} device, {memory.symmetric} symmetric heap), above "
                f"memory_budget={budget}: "
                + ", ".join(f"{s!r} {n.total}" for s, n in zip(stateful, needs))
            )
        for i, segment in enumerate(stateful):
            try:
                self._prepare_segment(segment)
            except Exception:
                for done in reversed(stateful[:i]):
                    _abort_quietly(done)
                raise
        for segment in stateful:
            _HOLDERS[segment] = weakref.ref(self)
        self._plans, self._stateful, self._record = plans, tuple(stateful), record
        self._memory = memory
        self._state = EngineState.PREPARED if self.captured else EngineState.READY

    def _prepare_segment(self, segment) -> None:
        """`segment.prepare`; in EP/TP every rank then learns every rank's outcome, so a
        failure on some ranks raises on all of them before any runs on (a failure inside
        the segment's own collective is the segment's to report). Every rank aborts the
        segment before raising, the ones whose prepare raised too (it may have allocated
        before raising)."""
        try:
            segment.prepare(self.ctx)
            error = None
        except Exception as exc:
            if not self._collective():
                _abort_quietly(segment)
                raise
            error = exc
        if not self._collective():
            return
        try:
            outcomes = self._gather(
                None if error is None else f"{type(error).__name__}: {error}"
            )
        except Exception as gather_error:
            _abort_quietly(segment)
            if error is not None:
                raise error from gather_error
            raise
        if error is not None:
            _abort_quietly(segment)
            raise error
        for rank, outcome in enumerate(outcomes):
            if outcome is not None:
                _abort_quietly(segment)
                raise PeerPrepareError(
                    f"rank {rank} could not prepare {segment.name}: {outcome}"
                )

    def _resolve_buckets(self) -> dict:
        plans = {}
        for b in self.buckets:
            captured = b in self.captured
            plan = self.template.resolve(b, captured)
            if plan.bucket != b:
                raise ValueError(f"the plan of bucket {b} is for bucket {plan.bucket}")
            if captured and not plan.graph_capturable:
                raise NotImplementedError(
                    f"bucket {b} is captured, but its plan is not graph-capturable: "
                    f"{plan.description}"
                )
            if self.parallel is not None and not plan.zero_tokens_ok:
                raise NotImplementedError(
                    f"bucket {b}: an EP/TP plan must run on ranks with no tokens: "
                    f"{plan.description}"
                )
            plans[b] = plan
        return plans

    def capture(self) -> None:
        """Warm up every captured bucket (compiles and first-call work happen here,
        not inside the caller's graph capture). The caller captures `forward` itself:
        the weights are per call, so a graph belongs to a layer, not to the engine.
        A failure on any rank moves the engine to FAILED on every rank."""
        self._require("capture", EngineState.PREPARED)
        try:
            for b, plan in self._plans.items():
                if b in self.captured and plan.warmup is not None:
                    plan.warmup()
            error = None
        except Exception as exc:  # noqa: BLE001  raised after the exchange
            error = exc
        self._settle("capture", error)
        self._state = EngineState.READY

    def forward(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        weights: MoeWeights,
        step: StepInfo | None = None,
        side_inputs: Mapping | None = None,
        hints: Mapping | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run one layer. `step` is required in EP/TP: the bucket comes from
        `step.max_tokens_across_ranks`, never from a hidden collective (a plan that needs
        the same count on every rank also reads `min_tokens_across_ranks`). `side_inputs`:
        the ones the plan reads, and any of its optional ones (`supports` tells which
        counts serve them); `hints`: optional, passed only to plans that use them. With
        `out`, the result is written there and `out` is returned (a tuple result: as
        its first element); without it, a plan whose output lives in a workspace
        returns a view that the next `forward` of this engine overwrites."""
        if self._state not in (EngineState.READY, EngineState.ACTIVE):
            needs = {
                EngineState.CREATED: "; call prepare() first",
                EngineState.PREPARED: "; call capture() first",
                EngineState.FAILED: "; only abort() is allowed",
            }.get(self._state, "")
            raise EngineStateError(
                f"forward needs a READY engine, it is {self._state.value}{needs}"
            )
        tokens = int(x.shape[0])
        fewest = tokens
        if step is None:
            if self.parallel is not None:
                raise ValueError(
                    "forward needs step=StepInfo(max_tokens_across_ranks=...) in EP/TP: "
                    "every rank must pick the bucket from the same value"
                )
            agreed = tokens
        else:
            agreed = int(step.max_tokens_across_ranks)
            if agreed < tokens:
                raise ValueError(
                    f"step.max_tokens_across_ranks={agreed} is below this rank's "
                    f"{tokens} tokens"
                )
            if step.min_tokens_across_ranks is not None:
                fewest = int(step.min_tokens_across_ranks)
                if fewest > tokens:
                    raise ValueError(
                        f"step.min_tokens_across_ranks={fewest} is above this rank's "
                        f"{tokens} tokens"
                    )
            elif self.parallel is not None:
                fewest = None
        if agreed > self.max_tokens:
            raise ValueError(f"{agreed} tokens exceed max_tokens={self.max_tokens}")
        plan = self._plans[bucket_of(agreed)]
        if plan.equal_tokens:
            if fewest is None:
                raise ValueError(
                    "forward needs step.min_tokens_across_ranks: the plan needs the "
                    f"same count on every rank ({plan.description})"
                )
            if fewest != agreed:
                raise ValueError(
                    f"ranks have {fewest} to {agreed} tokens: the plan needs the same "
                    f"count on every rank ({plan.description})"
                )
        side = dict(side_inputs or {})
        unknown = sorted(set(side) - plan.side_inputs - plan.optional_side_inputs)
        missing = sorted(plan.side_inputs - set(side))
        if unknown or missing:
            optional = (
                f" (optional {sorted(plan.optional_side_inputs)})"
                if plan.optional_side_inputs
                else ""
            )
            raise ValueError(
                f"side_inputs: the plan reads {sorted(plan.side_inputs)}{optional}; "
                f"missing {missing}, not read {unknown}"
            )
        if plan.supports is not None and not plan.supports(agreed):
            raise ValueError(
                f"the plan does not serve {agreed} tokens: {plan.description}"
            )
        optional = frozenset(side) & plan.optional_side_inputs
        if (
            optional
            and plan.supports_optional is not None
            and not plan.supports_optional(agreed, optional)
        ):
            raise ValueError(
                f"the plan does not serve {agreed} tokens with side inputs "
                f"{sorted(optional)}: {plan.description}"
            )
        used = {k: v for k, v in (hints or {}).items() if k in plan.hints}
        self.template.check_weights(weights)
        result = plan.run(x, topk_ids, topk_weights, weights, side, used, out)
        if out is not None:
            if isinstance(result, tuple):
                if result[0] is not out:
                    out.copy_(result[0])
                    result = (out, *result[1:])
            elif result is not out:
                out.copy_(result)
                result = out
        self._state = EngineState.ACTIVE
        return result

    def health(self) -> Health:
        """The stateful segments' health (collective): in EP/TP every rank gets every
        rank's reasons, each prefixed with its rank, so a failure on any rank moves
        the engine to FAILED on all of them. A segment whose `health()` raises is
        unhealthy."""
        self._require("health", *_PREPARED_STATES, EngineState.FAILED)
        if self._state == EngineState.FAILED:
            return Health(False, self._failure)
        reasons = []
        for segment in self._stateful:
            try:
                reason = segment.health()
            except Exception as exc:  # noqa: BLE001  a reason, exchanged with the rest
                reason = f"{segment.name}: health raised {type(exc).__name__}: {exc}"
            if reason:
                reasons.append(reason)
        if self._collective():
            try:
                gathered = self._gather(reasons)
            except Exception as exc:
                self._fail(f"health: the exchange raised {type(exc).__name__}: {exc}")
                raise
            reasons = [f"rank {r}: {s}" for r, ss in enumerate(gathered) for s in ss]
        if reasons:
            self._fail(*reasons)
        return Health(not reasons, tuple(reasons))

    def reset(self) -> None:
        """Restart the stateful segments' cross-rank state (collective). A failure on
        any rank moves the engine to FAILED on every rank."""
        self._require("reset", EngineState.READY, EngineState.ACTIVE)
        try:
            for segment in self._stateful:
                segment.reset()
            error = None
        except Exception as exc:  # noqa: BLE001  raised after the exchange
            error = exc
        self._settle("reset", error)

    def release(self) -> None:
        """Free the stateful segments on a healthy group (collective). A segment whose
        release raises moves the engine to FAILED; `abort()` then frees it and the
        segments after it."""
        self._require("release", EngineState.CREATED, *_PREPARED_STATES)
        for i, segment in enumerate(self._stateful):
            try:
                segment.release()
                self._drop_hold(segment)
            except Exception as exc:
                self._stateful = self._stateful[i:]
                self._fail(
                    f"{segment.name}: release raised {type(exc).__name__}: {exc}"
                )
                raise
        self._state = EngineState.RELEASED

    def abort(self) -> None:
        """Free this rank's state without communicating (after a peer failure). Every
        segment is aborted; the first error is raised after the last."""
        if self._state == EngineState.RELEASED:
            return
        errors = []
        for segment in self._stateful:
            try:
                segment.abort()
            except Exception as exc:  # noqa: BLE001  raised after the last segment
                errors.append(exc)
            self._drop_hold(segment)
        self._state = EngineState.RELEASED
        if errors:
            raise errors[0]

    # Internals.

    def _drop_hold(self, segment) -> None:
        if _holder(segment) is self:
            del _HOLDERS[segment]

    def _require(self, what, *states):
        if self._state not in states:
            allowed = ", ".join(s.value for s in states)
            only_abort = (
                "; only abort() is allowed" if self._state == EngineState.FAILED else ""
            )
            raise EngineStateError(
                f"{what} needs the engine {allowed}; it is {self._state.value}{only_abort}"
            )

    def _fail(self, *reasons) -> None:
        self._failure = reasons
        self._state = EngineState.FAILED

    def _settle(self, what, error) -> None:
        """After `capture()` or `reset()` ran on this rank (`error`: what it raised, or
        None): in EP/TP every rank learns every rank's outcome, so a failure on some
        ranks moves every rank to FAILED and raises there, its own error where it
        raised, `PeerError` elsewhere. A failure inside a collective of the step hangs
        the peers there, before this exchange; that one is the segment's to report."""
        outcome = None if error is None else f"{type(error).__name__}: {error}"
        if not self._collective():
            if error is not None:
                self._fail(f"{what} raised {outcome}")
                raise error
            return
        try:
            outcomes = self._gather(outcome)
        except Exception as gather_error:
            self._fail(
                f"{what}: the exchange raised {type(gather_error).__name__}: "
                f"{gather_error}"
            )
            if error is not None:
                raise error from gather_error
            raise
        failures = [
            f"rank {r}: {what} raised {o}"
            for r, o in enumerate(outcomes)
            if o is not None
        ]
        if not failures:
            return
        self._fail(*failures)
        if error is not None:
            raise error
        raise PeerError(failures[0])

    def _collective(self) -> bool:
        return self.ctx.comm is not None and self.ctx.world_size > 1

    def _gather(self, record) -> list:
        import torch.distributed as dist

        gathered = [None] * self.ctx.world_size
        group = self.ctx.process_group or self.ctx.comm
        dist.all_gather_object(gathered, record, group=group)
        return gathered


_PREPARED_STATES = (EngineState.PREPARED, EngineState.READY, EngineState.ACTIVE)


def _side_inputs(plan) -> str:
    """The side inputs a plan's forwards must and may pass."""
    return (
        f"side inputs {sorted(plan.side_inputs)}, optional "
        f"{sorted(plan.optional_side_inputs)}"
    )


def _check_agreement(gathered):
    """Raise PlanDisagreement, the same on every rank, unless all records are equal."""
    for rank, record in enumerate(gathered):
        if "error" in record:
            raise PlanDisagreement(f"rank {rank} could not prepare: {record['error']}")
    for rank, other in enumerate(gathered):
        if other != gathered[0]:
            raise PlanDisagreement(_difference(gathered[0], other, rank))


def _difference(reference, other, rank) -> str:
    """The first difference between rank 0's agreement record and `rank`'s."""
    head = f"ranks 0 and {rank} resolved different MoE plans: "
    if reference["aiter"] != other["aiter"]:
        return head + f"aiter {reference['aiter']} vs {other['aiter']}"
    if reference["digests"] != other["digests"]:
        names = sorted(set(reference["digests"]) | set(other["digests"]))
        differ = [
            n for n in names if reference["digests"].get(n) != other["digests"].get(n)
        ]
        return head + f"{', '.join(differ)} differ (a different file on one host?)"
    for mine, theirs in zip(reference["buckets"], other["buckets"]):
        if mine != theirs:
            shown = next(i for i in (2, 3, 4, 1, 0) if mine[i] != theirs[i])
            return head + f"bucket {mine[0]}: {mine[shown]} vs {theirs[shown]}"
    if reference["buckets"] != other["buckets"]:
        return head + "different buckets"
    for key in ("memory", "memory_budget"):
        if reference[key] != other[key]:
            return head + f"{key} {reference[key]} vs {other[key]}"
    key = "held_by_a_dropped_engine"
    if reference.get(key) != other.get(key):
        return head + (
            f"segments an engine dropped without release() or abort() held: "
            f"{reference.get(key)} vs {other.get(key)} (abort a failed engine on "
            "every rank, or give every rank a new template)"
        )
    return head + "different records"


def _canonical(value):
    """`value` as text that is the same in every process (no object addresses)."""
    if isinstance(value, functools.partial):
        args = [_canonical(a) for a in value.args]
        kwargs = [f"{k}={_canonical(v)}" for k, v in sorted(value.keywords.items())]
        return f"{_canonical(value.func)}({', '.join(args + kwargs)})"
    if inspect.isfunction(value) or inspect.ismethod(value) or inspect.isbuiltin(value):
        return f"{value.__module__}.{value.__qualname__}"
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        inner = ", ".join(
            f"{f.name}={_canonical(getattr(value, f.name))}"
            for f in dataclasses.fields(value)
        )
        return f"{type(value).__name__}({inner})"
    if isinstance(value, enum.Enum):
        return str(value)
    if isinstance(value, (list, tuple)):
        return "(" + ", ".join(_canonical(v) for v in value) + ")"
    if isinstance(value, Mapping):
        return (
            "{"
            + ", ".join(f"{k}: {_canonical(v)}" for k, v in sorted(value.items()))
            + "}"
        )
    if isinstance(value, torch.dtype):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return repr(value)
    if callable(value):
        kind = type(value)
        return f"{kind.__module__}.{kind.__qualname__}"
    return repr(value)


# Local MoE through the migration paths.

# The `fused_moe` arguments every forward passes: never a template's `options`.
_PER_CALL = (
    "hidden_states",
    "w1",
    "w2",
    "topk_weight",
    "topk_ids",
    "w1_scale",
    "w2_scale",
    "bias1",
    "bias2",
    "output",
)
# The per-call `fused_moe` tensors a template may declare (`side_inputs`); each
# changes the dispatch key.
LOCAL_SIDE_INPUTS = frozenset({"a1_scale", "a2_scale", "num_local_tokens"})
# FHMoE (the shared expert) and the EP scatter are not served by MoeEngine yet.
_NOT_SUPPORTED = (
    "shared_w1",
    "shared_w2",
    "shared_w1_scale",
    "shared_w2_scale",
    "shared_expert_id",
    "clamp_shared",
    "stage2_scatter",
)


@functools.cache
def _fused_moe_defaults() -> dict:
    from . import api

    return {
        name: p.default
        for name, p in inspect.signature(api.fused_moe).parameters.items()
        if p.default is not inspect.Parameter.empty
    }


def file_digest(path) -> str:
    """The sha256 of a file (a tuned table), or "missing"."""
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return "missing"


def _weights_signature(weights: MoeWeights) -> dict:
    sig = {}
    for f in dataclasses.fields(MoeWeights):
        t = getattr(weights, f.name)
        sig[f.name] = (
            None
            if t is None
            else (
                tuple(t.shape),
                t.dtype,
                getattr(t, "is_shuffled", False),
                getattr(t, "gate_up_interleave", None),
            )
        )
    return sig


@dataclass
class LocalTemplate(PlanSource):
    """A local (single-GPU) MoE geometry for `MoeEngine`, as `fused_moe` arguments.

    `weights`: one layer's weights; their shapes, dtypes and layout tags are those of
    every layer (meta tensors do, but then `capture()` has nothing to warm up with).
    `topk`: the routed experts per token. `hidden_dtype`: the dtype of `x`.
    `options`: the `fused_moe` keyword arguments every call shares (activation,
    quant_type, gate_mode, doweight_stage1, dtype, padding, expert_mask, ...).
    `side_inputs`: the per-call `fused_moe` tensors the calls pass (of
    `LOCAL_SIDE_INPUTS`); each changes the dispatch key, so every call passes them.
    """

    weights: MoeWeights
    topk: int
    hidden_dtype: torch.dtype = torch.bfloat16
    options: Mapping = field(default_factory=dict)
    side_inputs: frozenset = frozenset()

    allowed_side_inputs = LOCAL_SIDE_INPUTS

    def __post_init__(self):
        self.side_inputs = frozenset(self.side_inputs)
        unknown_side = sorted(self.side_inputs - self.allowed_side_inputs)
        if unknown_side:
            raise ValueError(
                f"side_inputs {unknown_side} are not per-call inputs "
                f"({sorted(self.allowed_side_inputs)})"
            )
        known = set(_fused_moe_defaults())
        bad = sorted(
            k
            for k in self.options
            if k not in known or k in _PER_CALL or k in LOCAL_SIDE_INPUTS
        )
        if bad:
            raise ValueError(f"options {bad} are not shared fused_moe arguments")
        unsupported = sorted(set(self.options) & set(_NOT_SUPPORTED))
        if unsupported:
            raise NotImplementedError(f"MoeEngine does not serve {unsupported} yet")
        self._signature = _weights_signature(self.weights)

    def _call(self, x, topk_ids, topk_weights, weights, side, out) -> dict:
        return {
            **_fused_moe_defaults(),
            **self.options,
            **side,
            "hidden_states": x,
            "w1": weights.w1,
            "w2": weights.w2,
            "topk_weight": topk_weights,
            "topk_ids": topk_ids,
            "w1_scale": weights.w1_scale,
            "w2_scale": weights.w2_scale,
            "bias1": weights.bias1,
            "bias2": weights.bias2,
            "output": out,
        }

    def _model_dim(self) -> int:
        from .shapes import get_inter_dim

        _, model_dim, _ = get_inter_dim(
            tuple(self.weights.w1.shape), tuple(self.weights.w2.shape)
        )
        return model_dim

    def _meta_call(self, bucket) -> dict:
        """A call of `bucket` tokens whose per-call tensors have no storage but the
        weights' device: per-call checks compare devices (the inline-sort fallback)."""
        from torch._subclasses.fake_tensor import FakeTensorMode

        device = self.weights.w1.device
        with FakeTensorMode():
            x = torch.empty(
                (bucket, self._model_dim()), dtype=self.hidden_dtype, device=device
            )
            ids = torch.empty((bucket, self.topk), dtype=torch.int32, device=device)
            weights = torch.empty(
                (bucket, self.topk), dtype=torch.float32, device=device
            )
            side = {
                name: torch.empty(1, device=device)
                for name in self.side_inputs & LOCAL_SIDE_INPUTS
            }
        return self._call(x, ids, weights, self.weights, side, None)

    def resolve(self, bucket: int, graph_capture: bool) -> BucketPlan:
        """The plans `fused_moe` runs for the counts of `bucket`. The dispatch key holds
        the bucket or a tuned tier inside it (`tuned.tuned_token`), and the activation
        dtype follows the count itself (`policy.activation_dtype_bounds`), so the bucket
        is resolved at its ends and on both sides of each bound and tier inside it;
        counts between two that share a plan get it too. Several plans: one
        `<first>-<last> tokens: <plan>` part each."""
        from .dispatch import tuned
        from .policy import activation_dtype_bounds

        lowest, highest = bucket_range(bucket)
        counts = {lowest, bucket}
        # A tier's key covers the counts up to the tier: the next count starts a part.
        for bound in (*activation_dtype_bounds(), *(t + 1 for t in tuned._all_tiers())):
            counts.update(
                m
                for m in (bound - 1, bound)
                if m >= lowest and (highest is None or m <= highest)
            )
        parts = []  # [first count, description, identity]
        for m in sorted(counts):
            plan = self._resolve_count(m)
            if not parts or parts[-1][1:] != list(plan):
                parts.append([m, *plan])
        if len(parts) == 1:
            description, identity = parts[0][1:]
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
            description = "; ".join(
                f"{label}: {p[1]}" for label, p in zip(labels, parts)
            )
            identity = "; ".join(f"{label}: {p[2]}" for label, p in zip(labels, parts))
        return BucketPlan(
            bucket,
            description,
            self._run,
            identity=identity,
            warmup=functools.partial(self._warmup, tuple(p[0] for p in parts)),
            side_inputs=self.side_inputs,
        )

    def _resolve_count(self, tokens) -> tuple:
        """`(description, identity)` of the plan `fused_moe` runs for `tokens` tokens."""
        from . import api

        for path, path_call in api.claiming_paths(self._meta_call(tokens)):
            if path.resolve is None:
                raise NotImplementedError(
                    f"path {path.name} claims {tokens} tokens, but MoeEngine does not "
                    "run it yet"
                )
            resolution = path.resolve(path_call)
            if resolution is None or resolution.plan is None:
                continue
            return (
                f"{path.name}: {resolution.plan.describe()}",
                _canonical(resolution.metadata),
            )
        raise NotImplementedError(f"{tokens} tokens: {api.NO_PATH}")

    def _run(self, x, topk_ids, topk_weights, weights, side, hints, out):
        from . import api

        return api.fused_moe(
            **self._call(x, topk_ids, topk_weights, weights, side, out)
        )

    def _warmup(self, counts):
        """Run once at each count (one per plan of the bucket)."""
        w1 = self.weights.w1
        if w1.is_meta or self.side_inputs:
            return
        experts, device = w1.shape[0], w1.device
        for m in counts:
            ids = (
                torch.arange(m * self.topk, dtype=torch.int32, device=device) % experts
            ).view(m, self.topk)
            x = torch.zeros(
                (m, self._model_dim()), dtype=self.hidden_dtype, device=device
            )
            topk_weights = torch.full(
                (m, self.topk), 1.0 / self.topk, dtype=torch.float32, device=device
            )
            self._run(x, ids, topk_weights, self.weights, {}, {}, None)

    def digests(self) -> dict:
        from .dispatch import tuned_table

        return {"tuned_table": tuned_table.digest()}

    def check_weights(self, weights: MoeWeights) -> None:
        theirs = _weights_signature(weights)
        for name, mine in self._signature.items():
            if theirs[name] != mine:
                raise ValueError(
                    f"weights.{name} is {theirs[name]}, the engine was prepared for "
                    f"{mine} (shape, dtype, is_shuffled, gate_up_interleave)"
                )

    def weight_layout(self):
        from . import api

        return api.build_problem(api.op_call(self._meta_call(1))).layout
