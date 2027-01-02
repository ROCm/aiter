# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Migration paths: the unit that moves from the legacy MoE code to aiter.moev2.

A path claims a subset of `fused_moe` calls through a predicate over the call arguments.
The legacy entry points ask `route_to_v2(call, entry)` which path, if any, takes a call;
with no path active this costs one cached boolean check. A claimed call may still be
handed back: `run` returns `DECLINED` when the resolver finds no plan it may run (a tuned
row naming a kernel family the path has not ported, a ranking region marked legacy, no
feasible listed structure), and the legacy code then runs the call as before. While
legacy's own tuned-table variables are set, or a power table has no current v2 copy
under AITER_SELECT=power, `route_to_v2` raises for a call a path claims.

Predicates run on every call, including during graph capture: they may read dtypes,
shapes and Python values, never tensor contents.

The selection is logged once (INFO) when AITER_MOEV2 is set or a path is selected. With
AITER_MOE_EXPLAIN=1, a call no active path claims logs each path's `why_not` reason
once.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

import importlib
import logging
import os
import sys
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime

from . import envs
from .dispatch import call_cache, overrides

logger = logging.getLogger("aiter")

# Path names agreed for the migration. Only these are accepted in
# AITER_MOEV2, so a typo fails loudly instead of silently running the legacy code.
PLANNED = (
    "a16w16",
    "a8w8_pt",
    "a8w8_ptok",
    "a8w8_blockscale",
    "a4w4",
    "a8w4",
    "a16w4",
    "a16wi4",
    "mxfp8",
    "nvfp4",
    "fhmoe",
    "comm_fused",
    "grouped_gfx1250",
    "mega_moe_v2",
    "mega_moe_tp",
    "mega_moe_gfx1250",
)


class _Declined:
    """`Path.run` result: run this call on the legacy code instead."""

    def __repr__(self):
        return "DECLINED"


DECLINED = _Declined()

# Where the legacy code consults the paths: "api" at the top of `fused_moe` (before the
# FHMoE dispatch, with the `fused_moe` parameters; skipped while torch.compile traces),
# "op" inside the `fused_moe_` custom op (with its parameters: enums as ints, the scatter
# context flattened), so torch.compile records the same op whichever code runs it;
# "fhmoe" inside the `fhmoe_` custom op, the same way, for calls with a shared expert;
# "comm_fused" at the top of `CommFusedMoeRuntime.run`, with `runtime` (the instance),
# its keyword arguments by name and `moe_args` (the `_fused_moe_impl` arguments);
# "mega_gfx1250" at the top of `MegaMoEGfx1250.forward`, with `mega` (the instance) and
# its arguments by name; "mega_v2" at the top of `MegaMoEV2.forward`, with `mega`, `x`
# (`x_bf16`) and the other arguments by name; "mega_tp" at the top of `MegaMoeTP.forward`,
# with `mtp` (the instance), `x` (`x_local`) and the other arguments by name; "stage2"
# at the top of `fused_moe_prepare_stage2`, with the `fused_moe_` arguments it passes on
# and its `config_shape` (`segments.staged.staged_call`), taken by the paths with a
# `staged` run.
ENTRIES = (
    "api",
    "op",
    "fhmoe",
    "comm_fused",
    "mega_gfx1250",
    "mega_v2",
    "mega_tp",
    "stage2",
)
STAGED = "stage2"


# `Path.tuned_tables` values.
FMOE = "fmoe"
FHMOE = "fhmoe"


@dataclass(frozen=True)
class Path:
    """One migration path.

    `claims(call)` / `run(call)`: `call` maps the parameter names of the path's `entry`
    function to the call's arguments; `route_to_v2` adds `call_cache.SIGNATURE`. `run`
    returns the output, or `DECLINED`.
    `graduated`: True, or the archs (`get_gfx_runtime()` values) the path runs on by
    default; the default needs a passed GPU gate on that arch.
    `graduated_claims(call)`: when the path runs by default (AITER_MOEV2 unset), it
    claims only the calls this also accepts, the formats its gate covered; None for all.
    A format added to a graduated path stays behind AITER_MOEV2 until its own gate.
    `dispatch_record(args, kwargs)`: for a legacy `get_2stage_cfgs(*args, **kwargs)` key,
    the v2 plan in the legacy snapshot record format, or None if the path does not take
    the key (not claimed, or declined). Used by the CPU differential test; the GPU cases
    of each path are in tests/moe_dispatch/gpu_differential.py.
    `segments`: the segments the path resolves plans from. `takes(problem)`: the
    `MoeProblem`s the path runs (its segments may accept more). The ranking checks use
    both.
    `supported_archs`: GPU architectures on which the path can claim calls. An empty set
    means the path does not declare an architecture restriction.
    `why_not(call)`: why `claims` refuses the call, or None; read only under
    AITER_MOE_EXPLAIN, for the calls no active path takes.
    `resolve(call)`: the `Resolution` `run(call)` would dispatch on, without running
    it (shapes, dtypes and weight tags only, so meta tensors do), or None if the path
    declines the key. `MoeEngine.prepare` resolves its buckets with it; None for paths
    the engine does not run.
    `tuned_tables`: the legacy tuned tables that the legacy code reads, and v2 reads
    converted, for the calls the path takes: `FMOE` (`AITER_CONFIG_FMOE` and the tables
    read with it), `FHMOE` (`AITER_CONFIG_FHMOE`), None (none: `_checked_tables`
    raises over no tuned table for its calls), or a function giving one of them for a
    call (a path whose calls read either, or some none).
    `staged(call, capture)`: for a path of the entry "op", its run of the calls of the
    entry "stage2" (`fused_moe_prepare_stage2`'s, as `fused_moe_` calls with their
    `config_shape`), which `claims`, `why_not` and `tuned_tables` judge as they judge
    the other calls; None for a path that takes none of them.
    """

    name: str
    claims: Callable[[Mapping], bool]
    run: Callable[[Mapping], object]
    graduated: bool | frozenset = False
    graduated_claims: Callable[[Mapping], bool] | None = None
    dispatch_record: Callable[[tuple, dict], object] | None = None
    entry: str = "api"
    segments: tuple = ()
    supported_archs: frozenset[str] = frozenset()
    why_not: Callable[[Mapping], str | None] | None = None
    takes: Callable[[object], bool] | None = None
    resolve: Callable[[Mapping], object] | None = None
    tuned_tables: str | Callable[[Mapping], str] | None = FMOE
    staged: Callable[[Mapping, bool], object] | None = None

    def __post_init__(self):
        if self.entry not in ENTRIES:
            raise ValueError(f"unknown entry {self.entry!r}; known: {ENTRIES}")
        if self.staged is not None and self.entry != "op":
            raise ValueError(f"path {self.name!r}: a staged run needs the entry 'op'")
        if not callable(self.tuned_tables) and self.tuned_tables not in (
            FMOE,
            FHMOE,
            None,
        ):
            raise ValueError(
                f"unknown tuned_tables {self.tuned_tables!r}; known: {FMOE}, {FHMOE}, None"
            )

    def graduated_here(self) -> bool:
        if isinstance(self.graduated, bool):
            return self.graduated
        try:
            return get_gfx_runtime() in self.graduated
        except (RuntimeError, KeyError):
            return False


# Modules that register the built-in paths; imported on first use, not at import time.
_BUILTIN_MODULES: tuple = (
    "aiter.moev2.migration.a8w8_pt",
    "aiter.moev2.migration.a16w16",
    "aiter.moev2.migration.a8w8_ptok",
    "aiter.moev2.migration.a8w8_blockscale",
    "aiter.moev2.migration.a4w4",
    "aiter.moev2.migration.a16w4",
    "aiter.moev2.migration.a16wi4",
    "aiter.moev2.migration.a8w4",
    "aiter.moev2.migration.mxfp8",
    "aiter.moev2.migration.nvfp4",
    "aiter.moev2.migration.fhmoe",
    "aiter.moev2.migration.comm_fused",
    "aiter.moev2.migration.grouped_gfx1250",
    "aiter.moev2.migration.mega_moe_gfx1250",
    "aiter.moev2.migration.mega_moe_v2",
    "aiter.moev2.migration.mega_moe_tp",
)

_REGISTRY: dict[str, Path] = {}
_builtin_loaded = False
_loading = threading.local()

# Guards _REGISTRY, _active and _generation. Never held while importing: a module holds
# its import lock while it runs register(), so a thread importing a path module directly
# would deadlock with a thread waiting for that module under this lock.
_lock = threading.RLock()


def _load_builtin():
    """Import the built-in path modules once, in order.

    A thread arriving while another imports them blocks in `import_module` until each
    module has run, so it returns with every built-in path registered. The modules'
    `register()` calls re-enter here on the importing thread and return at once.
    Loading counts as done only once each module's `PATH` is registered: a module
    imported directly runs this from its own `register()`, before its path is in. A
    failed import raises and leaves loading undone, so the next call imports again
    instead of selecting without the path.
    """
    global _builtin_loaded
    if _builtin_loaded or getattr(_loading, "active", False):
        return
    _loading.active = True
    try:
        for module in _BUILTIN_MODULES:
            importlib.import_module(module)
    finally:
        _loading.active = False
    with _lock:
        _builtin_loaded = all(
            path is not None and _REGISTRY.get(path.name) is path
            for path in (
                getattr(sys.modules[m], "PATH", None) for m in _BUILTIN_MODULES
            )
        )


def register(path: Path):
    _load_builtin()
    with _lock:
        if path.name not in PLANNED:
            raise ValueError(
                f"unknown moev2 path {path.name!r}; add it to PLANNED first"
            )
        if path.name in _REGISTRY:
            raise ValueError(f"moev2 path {path.name!r} is already registered")
        _REGISTRY[path.name] = path
        reload()


def unregister(name: str):
    with _lock:
        _REGISTRY.pop(name, None)
        reload()


def registered():
    _load_builtin()
    with _lock:
        return dict(_REGISTRY)


_active: tuple | None = None
_active_entries: frozenset | None = None
# Bumped by reload(): a selection or route computed across a reload is returned but not
# cached.
_generation = 0
# The last selection logged, and the (path, reason) pairs AITER_MOE_EXPLAIN has logged.
# The selection's log record carries the attribute SELECTION_RECORD.
SELECTION_RECORD = "moev2_selection"
_announced = None
_explained: set = set()


def active() -> tuple:
    """Registered paths selected by AITER_MOEV2, in registration order."""
    global _active, _active_entries
    selected = _active
    if selected is not None:
        return selected
    with _lock:
        generation = _generation
    selected = _select()
    with _lock:
        if generation == _generation:
            _active_entries = _entries_of(selected)
            _active = selected
    _announce(selected)
    return selected


def _announce(selected):
    """Log which paths run on v2, once per selection, when AITER_MOEV2 is set or a
    path is selected (the default with nothing graduated stays silent)."""
    global _announced
    if torch.compiler.is_compiling():
        return
    selection = envs.moev2_selection()
    names = tuple(p.name for p in selected)
    with _lock:
        if (selection == "default" and not names) or _announced == (selection, names):
            return
        _announced = (selection, names)
    from .dispatch.resolver import EXPLAIN_PREFIX

    raw = os.environ.get(envs.AITER_MOEV2, "")
    # Per process, not per call: the differential harness leaves it out of the dispatch
    # lines it compares.
    extra = {SELECTION_RECORD: True}
    if not names:
        logger.info(
            "%s%s=%r: every call on the legacy code",
            EXPLAIN_PREFIX,
            envs.AITER_MOEV2,
            raw,
            extra=extra,
        )
        return
    logger.info(
        "%s%s=%r: %s on aiter.moev2, every other call on the legacy code "
        "(%s=off runs every call on the legacy code)",
        EXPLAIN_PREFIX,
        envs.AITER_MOEV2,
        raw,
        ", ".join(names),
        envs.AITER_MOEV2,
        extra=extra,
    )


def _select() -> tuple:
    selection = envs.moev2_selection()
    # The rollback must work even when a path module fails to import.
    if selection == "off":
        return ()
    registry = registered()
    if selection == "on":
        return tuple(registry.values())
    if selection == "default":
        return tuple(p for p in registry.values() if p.graduated_here())
    unknown = sorted(selection - set(PLANNED))
    if unknown:
        raise ValueError(
            f"{envs.AITER_MOEV2} names unknown paths {unknown}; known: {', '.join(PLANNED)}"
        )
    missing = sorted(selection - set(registry))
    if missing:
        logger.warning(
            "%s: paths %s are not implemented yet", envs.AITER_MOEV2, missing
        )
    return tuple(p for p in registry.values() if p.name in selection)


def any_active(entry: str | None = None) -> bool:
    """Whether a path is active (at `entry`, if given)."""
    if entry is None:
        return bool(active())
    return entry in _entries(active())


# The call cache (`call_cache`): per call signature, the path that claims the call
# and its local dispatch decisions.
_ROUTES = call_cache.Store()


def route_to_v2(call: dict, entry: str = "api"):
    """The active path at `entry` that claims this call, or None for the legacy code.

    Cached per call signature (`call_cache`), which it leaves in `call` for the path's
    `run`. For a claimed call it raises while a legacy tuned-table variable the legacy
    code reads for the call is set (`envs.legacy_tuned_tables`), which v2 does not read,
    or a converted table or power table v2 would read is stale (`_checked_tables`).
    """
    if entry not in _entries(active()):
        return None
    mode = call_cache.mode()
    key = None if mode == call_cache.OFF else call_cache.signature(call, entry)
    cached = _ROUTES.get(key)
    if cached is call_cache.MISS:
        with _lock:
            generation = _generation
        cached = call_cache.Entry(_route(call, entry))
        with _lock:
            if generation == _generation:
                _ROUTES.put(key, cached)
    elif mode == call_cache.CHECK:
        call_cache.check(key, "route", cached.path, _route(call, entry))
    call[call_cache.SIGNATURE] = (mode, key, None if key is None else cached)
    return cached.path


def _entries(selected) -> frozenset:
    if selected is _active and _active_entries is not None:
        return _active_entries
    return _entries_of(selected)


def _entries_of(selected) -> frozenset:
    return frozenset(e for e in ENTRIES if any(_serves(p, e) for p in selected))


def _serves(path, entry) -> bool:
    """Whether `path` takes calls at `entry`: its own, and "stage2" for a path of "op"
    with a `staged` run."""
    if path.entry == entry:
        return True
    return entry == STAGED and path.entry == "op" and path.staged is not None


def _route(call, entry):
    by_default = envs.moev2_selection() == "default"
    for path in active():
        if not _serves(path, entry) or not path.claims(call):
            continue
        gate = path.graduated_claims
        if by_default and gate is not None and not gate(call):
            continue
        return _checked_tables(path, call)
    if overrides.explain():
        _explain_unclaimed(call, entry, by_default)
    return None


def _reads_limit_table(path, call, tables) -> bool:
    """The legacy code reads its swiglu_limit table for the call
    (`tuned_table.limit_tag_of`; `tables`: the call's `Path.tuned_tables`): only
    `fused_moe_` calls, without a dedicated table."""
    if call is None or path.entry != "op" or tables != FMOE:
        return False
    from aiter import ActivationType, QuantType

    from .dispatch import tuned_table
    from .policy import quant_remap

    quant_type = QuantType(call["quant_type"])
    try:
        return bool(
            tuned_table.limit_tag_of(
                quant_remap.get(quant_type, quant_type),
                ActivationType(call["activation"]),
                call.get("swiglu_limit"),
            )
        )
    except ValueError:
        return False


# The legacy variables of the tables v2 reads apart from the main one
# (`tuned_table.stage2_fp8`, `tuned_table.limit_lookup`), whose rows
# `AITER_MOEV2_TUNED_TABLE` does not carry.
_SIDE_TABLES = ("AITER_CONFIG_FMOE_STAGE2_FP8", envs.LEGACY_SWIGLU_LIMIT_TABLE)


def _checked_tables(path, call=None):
    """`path`, after checking the tuned tables a call reads (`Path.tuned_tables`, the
    call's): raises for a legacy tuned-table variable the legacy code reads for the call
    (`envs.legacy_tuned_tables`; for a call that reads the swiglu_limit table,
    `_reads_limit_table`, its variable too), which v2 does not read, and for a stale
    converted shipped table v2 would read, or under AITER_SELECT=power a power table
    without a current v2 copy (naming the command that regenerates it)."""
    tables = path.tuned_tables
    if callable(tables):
        tables = tables(call)
    if tables is None:
        return path
    fhmoe = tables == FHMOE
    legacy = envs.legacy_tuned_tables(fhmoe=fhmoe)
    limited = _reads_limit_table(path, call, tables)
    if limited and os.environ.get(envs.LEGACY_SWIGLU_LIMIT_TABLE, "").strip():
        legacy += (envs.LEGACY_SWIGLU_LIMIT_TABLE,)
    side = [n for n in legacy if n in _SIDE_TABLES]
    if side:
        raise ValueError(
            f"{', '.join(side)} set: aiter.moev2 takes this call (path {path.name}) "
            "and reads only its converted copy of that table, whatever "
            f"{envs.AITER_MOEV2_TUNED_TABLE} names: unset {', '.join(side)}, or set "
            f"{envs.AITER_MOEV2}=off to run the legacy code, which reads it"
        )
    if legacy:
        if envs.tuned_table_files():
            raise ValueError(
                f"{', '.join(legacy)} and {envs.AITER_MOEV2_TUNED_TABLE} are both set; "
                f"v2 reads only {envs.AITER_MOEV2_TUNED_TABLE} and legacy only "
                f"{', '.join(legacy)}: unset one"
            )
        raise ValueError(
            f"{', '.join(legacy)} set: aiter.moev2 takes this call (path {path.name}) "
            f"and does not read it; name the table in {envs.AITER_MOEV2_TUNED_TABLE} "
            f"with {envs.AITER_MOEV2_TUNED_TABLE_MODE} instead (it reads legacy tuned "
            f"CSVs too), or unset {', '.join(legacy)} "
            f"({envs.AITER_MOEV2}=off runs the legacy code, which reads it)"
        )
    from .dispatch import tuned_table

    power_stale = tuned_table.stale_power(swiglu_limit=limited, fhmoe=fhmoe)
    if power_stale:
        raise ValueError(tuned_table.power_stale_message(power_stale))
    stale = tuned_table.stale(swiglu_limit=limited, fhmoe=fhmoe)
    if stale:
        raise ValueError(tuned_table.stale_message(stale))
    return path


def _explain_unclaimed(call, entry, by_default=False):
    """AITER_MOE_EXPLAIN: log why each active path at `entry` refuses the call, once per
    path and reason."""
    if torch.compiler.is_compiling():
        return
    for path in active():
        if not _serves(path, entry) or path.why_not is None:
            continue
        # Explaining must not break the call it explains.
        try:
            reason = path.why_not(call)
        except Exception as error:  # noqa: BLE001
            reason = f"why_not raised {type(error).__name__}: {error}"
        gate = path.graduated_claims
        if reason is None and by_default and gate is not None and not gate(call):
            reason = f"a format not graduated yet (set {envs.AITER_MOEV2} to run it)"
        if reason is None:
            continue
        with _lock:
            if (path.name, reason) in _explained:
                continue
            _explained.add((path.name, reason))
        from .dispatch.resolver import EXPLAIN_PREFIX

        logger.info(
            "%spath %s does not claim a call (%s); the legacy code runs it",
            EXPLAIN_PREFIX,
            path.name,
            reason,
        )


def reload():
    global _active, _active_entries, _generation, _announced
    with _lock:
        _active = None
        _active_entries = None
        _generation += 1
        _announced = None
        _explained.clear()
        call_cache.clear()
