# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The `Segment` interface, capabilities and parameters.

A segment is a thin adapter over one kernel family that covers a span of the op chain.
It declares what it can run as `Cap`s; anything a problem has that no `Cap` declares
(a feature, a shared expert, a tail, padding, an extra) rejects the segment, so a new
input never reaches a kernel that would silently ignore it.

A `Cap` matches each kind of problem field (key fields, features, extras, call facts)
as `problem.MoeProblem` defines it.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

from dataclasses import dataclass, field, replace

from aiter.ops.moe_limits import SWIGLU_DEFAULT_LIMIT

from ..dispatch.ops import Op
from ..problem import FrozenMap, MoeProblem


class Params(FrozenMap):
    """A segment's or plan's parameters: an immutable mapping with attribute access."""

    __slots__ = ()

    def __init__(self, items=None, **kwargs):
        super().__init__({**(items or {}), **kwargs})

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def replace(self, **kwargs) -> "Params":
        return Params(self, **kwargs)

    def __repr__(self):
        return "Params(" + ", ".join(f"{k}={v!r}" for k, v in self.items()) + ")"


def _short(dtype):
    return str(dtype).removeprefix("torch.")


# `Cap.clamps` values. RUNTIME: the kernel clamps at whatever value the call sets, or
# not at all.
RUNTIME = "runtime"
# SiLU and Swiglu at the call's clamp.
RUNTIME_CLAMPS = FrozenMap(
    {"silu": frozenset({RUNTIME}), "swiglu": frozenset({RUNTIME})}
)
# Swiglu only at the clamp the kernels build in (7.0, never unclamped); SiLU
# unclamped only.
FIXED_SWIGLU = FrozenMap({"swiglu": frozenset({SWIGLU_DEFAULT_LIMIT})})
# FIXED_SWIGLU's Swiglu, and SiLU at the call's clamp.
RUNTIME_SILU = FrozenMap(
    {"silu": frozenset({RUNTIME}), "swiglu": frozenset({SWIGLU_DEFAULT_LIMIT})}
)


def with_clamps(caps, clamps) -> tuple:
    """`caps` with `Cap.clamps` set to `clamps`."""
    return tuple(replace(cap, clamps=clamps) for cap in caps)


# Extras every segment takes at launch anyway (the caller's block size; `staged`, a
# `fused_moe_prepare_stage2` call's key resolved again where it resolved to a whole
# graph, whose stage 2 the call replaces). They key the problem for the tuned-row
# checks that read them, so no capability has to list them.
LAUNCH_EXTRAS = frozenset({"block_size_M", "staged"})
# Extras only a tuned-row check reads: which row runs, not what a segment launches
# (legacy's `_exclude_flydsl_blockscale`, read by
# `flydsl_gfx942_blockscale.unsupported_reason`).
ROW_EXTRAS = frozenset({"exclude_flydsl_blockscale"})


@dataclass(frozen=True)
class Cap:
    """One combination a segment supports. `None` means "any"; sets mean membership.

    How each kind of field matches (closed for features and extras, open for facts):
    `MoeProblem`. `features`: every feature the problem uses. `extras`: every extra it
    sets. `facts`: `CallFacts` field -> the value the call must have. `clamps`, read
    only for a segment that covers `Op.ACT`: activation kind -> every clamp its kernels
    apply to that activation (`RUNTIME`: any value, or none), closed: a kind it does
    not list runs unclamped only (`applies_clamp`). A segment whose
    `Cap`s name a fact usually has a fallback structure for the same tuned row: with
    the fact, the row runs the fewer segments (`resolver.match_row`); without it, the
    fallback.
    """

    arch: frozenset | None = None
    act_in: frozenset | None = None  # ScaleSpecs
    w1: frozenset | None = None
    w2: frozenset | None = None
    out_dtype: frozenset | None = None
    activation: frozenset | None = None  # ActSpec.kind values
    gate_mode: frozenset | None = None
    shuffle: frozenset | None = None
    g1u1: frozenset | None = None
    features: frozenset = frozenset()
    pads: bool = False  # hidden/intermediate padding supported
    extras: frozenset = frozenset()  # extras keys understood
    shared: bool = False
    parallel: bool = False
    tail: bool = False
    facts: FrozenMap = field(default_factory=FrozenMap)
    clamps: FrozenMap = field(default_factory=FrozenMap)

    def applies_clamp(self, activation) -> bool:
        """The kernels apply `activation`'s clamp (an `ActSpec`): one `clamps` lists
        for its kind (`RUNTIME`: any, unclamped too), or none for a kind it does not
        list."""
        values = self.clamps.get(activation.kind)
        if values is None:
            return activation.swiglu_limit is None
        return RUNTIME in values or activation.swiglu_limit in values

    def reject_reason(self, p: MoeProblem, act: bool = False) -> str | None:
        """Why this capability does not cover `p`, or None if it does. `act`: the
        segment covers `Op.ACT`, so `clamps` applies."""
        layout = p.layout
        checks = (
            ("arch", self.arch, p.arch, str),
            ("act_in", self.act_in, p.act_in, str),
            ("w1", self.w1, p.w1, str),
            ("w2", self.w2, p.w2, str),
            ("out dtype", self.out_dtype, p.out_dtype, _short),
            ("activation", self.activation, p.activation.kind, str),
            ("gate mode", self.gate_mode, layout.gate_mode, str),
            ("weight shuffle", self.shuffle, layout.shuffle, str),
            ("g1u1", self.g1u1, layout.g1u1, str),
        )
        for what, allowed, value, show in checks:
            if allowed is not None and value not in allowed:
                return f"{what} {show(value)} not in {{{', '.join(sorted(map(show, allowed)))}}}"
        missing = sorted(p.features - self.features)
        if missing:
            return f"feature {', '.join(missing)} not supported"
        if not self.pads and (layout.hidden_pad or layout.intermediate_pad):
            return "hidden/intermediate padding not supported"
        unknown = sorted(set(p.extras) - self.extras - LAUNCH_EXTRAS - ROW_EXTRAS)
        if unknown:
            return f"extras {', '.join(unknown)} not understood"
        for what, allowed, value in (
            ("shared expert", self.shared, p.shared),
            ("parallel spec", self.parallel, p.parallel),
            ("tail", self.tail, p.tail),
        ):
            if value is not None and not allowed:
                return f"{what} not supported"
        for fact, required in self.facts.items():
            if getattr(p.call, fact) != required:
                return f"call fact {fact} is not {required}"
        if act and not self.applies_clamp(p.activation):
            clamp = p.activation.swiglu_limit
            shown = "unclamped" if clamp is None else f"clamped at {clamp:g}"
            return f"{p.activation.kind} {shown} not supported"
        return None


@dataclass(frozen=True)
class RowRejection:
    """A tuned row a segment cannot run. `warning` is logged as is; None is silent."""

    warning: str | None


# No extra stage 1 parameters (`DefaultKernels.options`).
NO_OPTIONS = FrozenMap()


# Shapes whose `UntunedFallback` this process reported. Not legacy's set: a key goes to
# one side for good, and the differential runs both sides on each key.
_untuned_reported = set()


class UntunedFallback(str):
    """The legacy `_warn_untuned_flydsl` line for `keys` (`MoeProblem.log_keys`): a
    warning the first time per shape (the keys without the token count), debug after."""

    def __new__(cls, keys, fallback):
        line = super().__new__(
            cls, f"[fused_moe] no tuned FlyDSL config for {keys}, using {fallback}"
        )
        line.shape = keys[:2] + keys[3:]
        return line

    def emit(self, logger):
        if self.shape in _untuned_reported:
            logger.debug(str(self))
            return
        _untuned_reported.add(self.shape)
        logger.warning(
            f"{self}. (Reported once per shape; other untuned token counts are not "
            "logged.)"
        )


@dataclass(frozen=True)
class DefaultKernels:
    """A legacy default branch's choice: both stages' kernels, `block_m`, split-K and
    the warning logged (None: none). `options`: extra stage 1 parameters."""

    kernel1: str
    kernel2: str
    block_m: int
    ksplit: int
    warning: str | None
    options: FrozenMap = NO_OPTIONS


@dataclass(frozen=True)
class MemoryNeed:
    """Bytes per rank: `device` memory and `symmetric` (peer-visible) heap memory."""

    device: int = 0
    symmetric: int = 0

    def __add__(self, other: "MemoryNeed") -> "MemoryNeed":
        return MemoryNeed(self.device + other.device, self.symmetric + other.symmetric)

    @property
    def total(self) -> int:
        return self.device + self.symmetric


# The values of `Segment.reach`, described there.
REACHES = ("ranked", "tuned", "hibernating", "ahead", "deterministic")


class Segment:
    """Base class of every segment: the reference for its attributes and methods.

    Attributes, grouped by who reads them. Adding one means documenting it here.

    Identity and dispatch (read by the resolver, the ranking, `coverage.py` and the
    executor):

    - `name`: unique; plans, logs, `AITER_MOE_EXPLAIN`, the ranking table and
      `hibernating.py` name the segment by it. Convention: `<family>.<stage>[_variant]`, e.g. `ck.gemm1`
      (`sort` and `quant.*` excepted).
    - `prefixes`: the kernel-name families (`kernel_names.FAMILIES`) whose tuned rows
      the segment runs (`owns`). Empty for segments no tuned row names (sort, quant).
    - `covers`: `(first, last)` ops of the chain (`dispatch.ops.Op`) it implements; the
      next segment of a plan starts at the op after `last`. A stage 1 covers
      `(GEMM1, ACT)`, or `(GEMM1, QUANT_INTER)` when it writes GEMM2's input format
      itself, starting at `QUANT_A1` when it also quantizes the caller's activations; a
      stage 2 `(GEMM2, REDUCE)`; the 1-stage ASM kernels `(QUANT_A1, REDUCE)`; a
      whole-graph implementation `(SORT, REDUCE)`. A segment launches kernels for the
      ops it covers and no others: where a kernel would leave an op to an extra launch,
      the plan has a segment for that op, or the segment declines the row.
    - `capabilities`: the `Cap`s it supports. A problem no `Cap` covers rejects the
      segment (`reject_reason`); no `Cap` at all accepts nothing.
    - `reach` (`REACHES`, checked by `coverage.segment_errors`): how dispatch gets to
      the segment without a tuned row. A tuned row runs the segment that owns its kernel
      name whatever its reach. "ranked": in some ranking entry; tuned rows may run it
      too, and are not checked (a retune that drops its last row leaves it reachable).
      "tuned": in no ranking entry, so run only through tuned rows, as in legacy; some
      shipped tuned row runs it. "hibernating": in no ranking entry and run by no
      shipped row, only by a table passed with AITER_MOEV2_TUNED_TABLE or by a test; it
      needs a GPU test (tests/moe_dispatch/hibernating.py). "ahead": in no ranking
      entry, an `ahead_of_dispatch` segment, which the resolver runs where it is
      feasible, as legacy does before its dispatch. "deterministic": in no ranking entry
      and run by no shipped row; only a `deterministic=True` call reaches it, whose
      pipeline `LocalDispatch` resolves ahead of the key's lookup
      (`segments.deterministic`).
    - `ahead_of_dispatch`: legacy `_fused_moe_impl` runs the segment without reading
      a tuned row or logging a lookup: before its dispatch, from call facts the key
      does not have (`small_m.SmallMBf16`), or as the first branch of
      `get_2stage_cfgs`, from a key field no tuned row is keyed on (`nvfp4.moe`).
      Where a whole-graph plan of it is feasible, the resolver reads no tuned row, and
      `LocalDispatch` logs no lookup for the call.
    - `skips_presort_warning`: legacy returns the segment's result before it warns
      that a registered presort is ignored (`small_m.SmallMBf16`), so `executor.run`
      does not warn for its plan either.
    - `checks_unowned_rows`: a tuned row whose kernels no segment of the path runs is
      not declined at once but checked with this segment's `check_unowned_row`:
      discarded where legacy discards it, and under AITER_BYPASS_TUNE_CONFIG ignored
      where legacy keeps it, both then taking the default ranking; declined otherwise.
      For a path whose legacy entry raises on the plans of those kernels, after its
      discard checks (FHMoE).
    - `legacy_whole_graph` (migration only): legacy runs the plans of this segment as
      one whole-graph implementation (`segments.flydsl_gfx942`, the gfx942 FlyDSL
      pipelines): the resolver logs legacy's one line for them, naming the stage 1's
      `legacy_label`, and applies its checks of a whole-graph row (the stage 1's
      `check_row`), and no lookup after the sort, fused decode sort or staged stage 2
      follows (`resolver.legacy_whole_graph`).

    Plan parameters (declared for the tuner and the engine):

    - `structure_params`: parameters that change a boundary buffer, a wire format or a
      buffer size (sort `block_m`, a dispatch scheme, a capacity), so every segment of
      a plan and every rank must agree on them; the tuner enumerates their values as
      separate structures. Today `block_m` is a plan field (`MoePlan.params`, copied to
      `MOEMetadata.block_m`). After the kernels are chosen, the resolver hands a
      segment the plan's value of each one it declares and does not set, and fails the
      plan when a segment sets one to another value than the plan or another segment
      (`resolver.plan_mismatch`).
    - `rank_local_params`: True if the local parameters (tiles, a bundle entry) may be
      picked from the rank's own tokens, because they never change the wire. False: all
      ranks use the same ones.

    Runtime and collective behavior (for the planned `MoeEngine`; nothing reads them
    yet):

    - `stateful`: keeps state across calls (symmetric memory, compiled bundles,
      workspaces), so the engine creates, prepares and releases one instance per
      structure.
    - `zero_tokens_ok`: runs, and joins its collectives, on a rank with no tokens. EP
      problems exclude segments without it: idle data-parallel ranks still call every
      layer.
    - `hints`: optional per-call inputs that only help speed, e.g. `"next_topk_ids"`
      (`MegaMoEGfx1250` prefetches the next layer's plan). The engine passes a hint only
      to segments that declare it; ignoring one is always correct, and hints are never
      part of the key.
    - `output_lifetime`: "caller" (the result is the caller's) or "until_next_forward"
      (a view of an internal buffer that the next forward overwrites; the engine copies
      it into `out=` when given).
    - `lossy_values`: structure values that change numerics, e.g.
      `{"p2p_quant": {"fp8_1x32"}}`; `comm_precision` filters them out.
      `default_lossy`: the subset the kernel uses by default today (allowed under
      `comm_precision="kernel_default"`).

    Methods. Every segment implements `reads` and `produces` and declares `name`,
    `covers` and `capabilities`; stages implement `build` (and subclass `stage.Stage1`
    or `stage.Stage2`), sort and quant segments `run`. The rest have defaults:

    - Execution: `execute(run, params)`, which `executor.run` calls on each segment of
      the plan in order: it runs the segment's ops, reading and writing `run.values` by
      `Buf` kind. No default: every segment of a plan `executor.run` runs implements it
      (the stateful, collective and grouped segments run through their own paths).
      `check_call(run)`, which `executor.run` calls on each segment first, raises where
      legacy raises on the call before it sorts.
    - Feasibility: `reject_reason` (from the `Cap`s, call facts included), which the
      resolver calls; `accepts` is `reject_reason(p) is None`. A segment that overrides
      either, or whose `Cap`s require call facts, cannot be in the last structure of a
      ranking region (`ranking._shape_free`).
    - Boundaries, which the op chain's dependencies fix (defined in `dispatch.ops`):
      `reads(p)`, `produces(p, params)` (the primary output), `side_outputs(p,
      params)`. The resolver chains segments whose formats match, before the kernels
      are chosen (`produces` with empty params). `reads_with(p, params)`: what it reads
      once its kernel is chosen (default `reads(p)`); after the choice the resolver
      matches each against what is handed on with the chosen params and fails the plan
      on a mismatch (`resolver.plan_mismatch`). The coverage gate checks the boundaries
      against the dependencies (`ops.span_errors`), and `executor.run` in the call
      cache's check mode that `execute` writes exactly the declared kinds.
    - Tuned rows: `owns` (from `prefixes`), `fits_row` (the plan structure cannot run
      the owned row, another may: a fused segment for a row its unfused fallback runs
      too), `check_row` (the row is discarded, as legacy discards it, with an optional
      warning), `declines_row` (migration only: the row goes back to the legacy code),
      `row_params` (what the row sets besides the kernel names), `check_unowned_row`
      (a row no segment of the path owns: see `checks_unowned_rows`).
    - Without a tuned row: `default_params(p)`, the `Params` it runs at, None where
      legacy runs it only from tuned rows (any `reach` but "ranked"). A stage 1's params
      also hold the plan's `block_m`, `ksplit` and `nt`, as legacy's default branches pick
      them; `default_warning(p)` is the line legacy logs when it runs them.
    - Tuning: `param_space(p)`, the candidates the tuner may try for `p`, one `Params`
      each: `kernel` and the structure values (`block_m`, `nt`, `ksplit`) that the
      other segments of the plan must share. It reads the family's own instance list,
      filtered by the problem as the legacy tuner's `gen_*_task` for the family
      filters it; () for a problem the segment does not accept, one the legacy
      `tune()` skips (`defaults.tunable`; FlyDSL lists per-1x32 bf16 X with MXFP4 or
      int4 weights on gfx942 too), or one where dispatch would discard the tuned
      row. `params_reason(p, params)` / `params_valid`: whether a tuned row's
      choice is one of them, by `effective_kernel` (what runs under a name) and the
      candidate's other fields; only a report reads it, not dispatch.
    - Stage 2 only: `stage2_kernel` (a rename of the tuned name, e.g. fp4 to fp8).
    - Launch: `build(p, params)` binds the kernel wrapper, `metadata_fields` the
      `MOEMetadata` fields it sets (not `fuse_quant`, `skip_inter_quant` or
      `output_aux`, which the resolver reads off the boundaries), `call_args(c)` the
      arguments taken from the call; `stage.Stage1.stage1_args` and
      `stage.Stage2.stage2_args` the arguments of a family's kernel,
      `stage.Stage1.raw_input` the caller's activations as a stage 1 quantizing them
      itself reads them, `stage.Stage2.launch` the launch (`comm_fused.stage2_rs`
      runs the plan's stage 2 kernel through its runner).
    - Lifecycle, for stateful segments (`MoeEngine` calls them on the segments a plan
      lists in `BucketPlan.stateful`, each instance once): `workspace_bytes()` is the
      `MemoryNeed` that `prepare` will allocate, known before it does (the engine sums
      it and checks `memory_budget` first); `prepare(ctx)` compiles and
      allocates (may be collective); `health()` is None, or why the segment failed;
      `reset()` restarts its cross-rank state (collective); `release()` frees it on a
      healthy group (collective); `abort()` frees this rank's state without
      communicating.

    Read off specific segments, not declared here: `flat` (`sort.flat`), `post_reduce`
    (`sort.post_reduce`), and `out_buffer` and `split_out` (stage 1s that write GEMM2's
    input; `stage.Stage1`).
    """

    name: str = ""
    prefixes: tuple = ()
    covers: tuple = (Op.SORT, Op.SORT)
    capabilities: tuple = ()
    reach: str = "ranked"
    ahead_of_dispatch: bool = False
    skips_presort_warning: bool = False
    checks_unowned_rows: bool = False
    legacy_whole_graph: bool = False
    structure_params: frozenset = frozenset()
    rank_local_params: bool = False
    stateful: bool = False
    zero_tokens_ok: bool = True
    hints: frozenset = frozenset()
    output_lifetime: str = "caller"
    lossy_values: FrozenMap = FrozenMap()
    default_lossy: FrozenMap = FrozenMap()

    def reject_reason(self, p: MoeProblem) -> str | None:
        """None if some capability covers `p`, else the reason of the closest one."""
        if not self.capabilities:
            return "no capabilities declared"
        reasons = []
        for cap in self.capabilities:
            reason = cap.reject_reason(p, self.applies_activation)
            if reason is None:
                return None
            reasons.append(reason)
        return reasons[0] if len(reasons) == 1 else "; ".join(dict.fromkeys(reasons))

    def accepts(self, p: MoeProblem) -> bool:
        return self.reject_reason(p) is None

    @property
    def applies_activation(self) -> bool:
        """It covers `Op.ACT`, so its capabilities say which clamps it applies."""
        return self.covers[0] <= Op.ACT <= self.covers[1]

    def default_params(self, p: MoeProblem) -> Params | None:
        """The params it runs at without a tuned row, or None (see the class)."""
        return None

    def default_warning(self, p: MoeProblem) -> str | None:
        """For a stage 1: the warning logged when it runs at `default_params`."""
        return None

    def param_space(self, p: MoeProblem) -> tuple:
        return ()

    def effective_kernel(self, p: MoeProblem, params: Params):
        """What runs under `params`' kernel, to compare a choice with `param_space`:
        the name, unless this segment runs one name as another."""
        return params.get("kernel", "")

    def params_reason(self, p: MoeProblem, params: Params) -> str | None:
        """None if `params` (a choice's, over the plan's) is a candidate of
        `param_space(p)`: the same `effective_kernel` and the candidate's other fields.
        Else "no candidates", "not a candidate" (no candidate has its effective kernel)
        or "differs: <fields>", the fields of the closest such candidate."""
        space = self.param_space(p)
        if not space:
            return "no candidates"
        kernel = self.effective_kernel(p, params)
        differs = []
        for candidate in space:
            if self.effective_kernel(p, candidate) != kernel:
                continue
            fields = [
                f
                for f, v in sorted(candidate.items())
                if f != "kernel" and params.get(f) != v
            ]
            if not fields:
                return None
            differs.append(fields)
        if not differs:
            return "not a candidate"
        return "differs: " + ", ".join(min(differs, key=lambda f: (len(f), f)))

    def params_valid(self, p: MoeProblem, params: Params) -> bool:
        return self.params_reason(p, params) is None

    def owns(self, kernel) -> bool:
        """Whether this segment runs the parsed tuned kernel name `kernel`."""
        return kernel is not None and kernel.family in self.prefixes

    def reads(self, p: MoeProblem) -> tuple:
        """The boundary `Buf`s this segment reads, each from the last segment before it
        that produced that kind. None in a field but `kind` reads any value; a frozenset
        of `rows` or `scales`, any of those."""
        raise NotImplementedError(self.name)

    def reads_with(self, p: MoeProblem, params: Params) -> tuple:
        """The `Buf`s it reads with its kernel chosen (`params`): `reads(p)`, narrowed
        where the kernel fixes a format or a `block_m`."""
        return self.reads(p)

    def produces(self, p: MoeProblem, params: Params):
        """The `Buf` its last op writes: what it hands to the next segment, with one
        `rows`, `scales` and `pad` value (`params` empty before the kernels are chosen:
        a format the kernel fixes is then None, any)."""
        raise NotImplementedError(self.name)

    def side_outputs(self, p: MoeProblem, params: Params) -> tuple:
        """The `Buf`s its earlier ops write that a later segment reads, each with one
        value per field as `produces`."""
        return ()

    def fits_row(self, p: MoeProblem, row) -> bool:
        """Whether a plan with this segment can run tuned `row`, which some segment of
        the plan owns; False leaves the row to another structure."""
        return True

    def check_row(self, p: MoeProblem, row, kernel_name1="") -> RowRejection | None:
        """Whether this segment can run tuned `row` for `p` (None: it can)."""
        return None

    def declines_row(self, p: MoeProblem, row) -> str | None:
        """Why tuned `row` goes back to the legacy code for `p`, though owned, or None."""
        return None

    def check_unowned_row(self, p: MoeProblem, row) -> RowRejection | str | None:
        """With `checks_unowned_rows`: what legacy does with tuned `row`, whose kernels
        no segment of the path runs, for `p`: discards it (a `RowRejection`), raises
        on it (why, a str) or keeps it (None)."""
        return None

    def legacy_label(self, kernel1, kernel2) -> str:
        """For a `legacy_whole_graph` stage 1: the name legacy's log gives the whole
        graph of the plan's kernels."""
        raise NotImplementedError(self.name)

    def stage2_kernel(self, p: MoeProblem, kernel_name1, kernel_name2) -> str:
        """For a stage 2: the kernel name it runs for these tuned names."""
        return kernel_name2

    def row_params(self, p: MoeProblem, row) -> dict:
        """Parameters tuned `row` gives this segment beyond the kernel names."""
        return {}

    def metadata_fields(self, p: MoeProblem, params: Params) -> dict:
        """`MOEMetadata` fields this segment sets (`block_m` replaces the plan's)."""
        return {}

    def build(self, p: MoeProblem, params: Params):
        raise NotImplementedError(self.name)

    def call_args(self, c) -> dict:
        """For a stage of a `per_1x32` plan: arguments from the call (`executor.Call`)
        its launch adds to the ones `build` binds (`stage.Stage1`)."""
        return {}

    def check_call(self, run) -> None:
        """Raise where legacy raises on the call before it sorts (`run`:
        `executor.Run`)."""

    def execute(self, run, params: Params) -> None:
        """Run this segment's ops on `run` (`executor.Run`), in plan order: read the
        boundary values it reads from `run.values`, store the ones it produces and its
        side outputs, and no others."""
        raise NotImplementedError(f"{self.name}: no execute")

    def workspace_bytes(self) -> MemoryNeed:
        """For a stateful segment: what `prepare` allocates, per rank."""
        return MemoryNeed()

    def check_context(self, ctx) -> None:
        """For a stateful segment: raise if it cannot serve `ctx`. The engine checks
        every stateful segment on every rank before any prepares, and in EP/TP a refusal
        on one rank raises on all of them, so no rank enters a collective `prepare` its
        peers refused."""

    def prepare(self, ctx) -> None:
        """For a stateful segment: compile and allocate (`ctx`: `engine.EngineContext`,
        which `check_context` accepted)."""

    def health(self) -> str | None:
        return None

    def reset(self) -> None:
        pass

    def release(self) -> None:
        pass

    def abort(self) -> None:
        pass

    def __repr__(self):
        return f"<segment {self.name}>"
