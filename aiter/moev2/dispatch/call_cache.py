# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""What v2 decides for a call, cached per call signature: the path `route_to_v2` picks
and, for a local path, the dispatch decision of `LocalDispatch.run`.

Deciding afresh runs each active path's `why_not` and builds the dispatch key twice, on
every call, while a model repeats a few signatures on every layer and step. The decision
depends only on `signature(call, entry)`, which projects each parameter of the entry
function by its class in `PARAMS`:

- VALUE: by value (Python scalars, enums, dtypes);
- PRESENT: whether it is None;
- WEIGHT: dtype, shape and the `is_shuffled` / `gate_up_interleave` tags;
- ROWS: dtype, the shape after the first dimension, and the first dimension (the token
  count) bucketed with `get_padded_M`;
- EXEC: not at all; only the execution reads it, and the execution runs on every call;

and adds what the decision reads besides the parameters: the activation dtype (which
depends on the raw token count, for a `fused_moe_prepare_stage2` call that of its
`config_shape`; memoized on its inputs and `ACTIVATION_ENV`), the arch
and CU count, AITER_ONLINE_TUNE, AITER_MOE_EXPLAIN, legacy's
grouped gfx1250 branch, the gfx942 a8w4 weight relayout tag (`w1` or `w1_scale`), the
`gate_up_interleave` tag of `w1_scale` (the a16w4 SiTUv2 guard reads it), the model
key (`AITER_CONFIGS.set_model_key`, whose overlay the tuned tables read), and
the call's `MoeProblem.call` (`local.call_facts`: the raw token count against the
output size, four stage 2 environment variables, the layout of the activations and
routing tensors, `topk_weight` included, and the route count against the experts).
What the dispatch caches read on a miss (tuned tables, `overrides`) they already freeze
until `tuned.clear_cache()`, which clears these caches too (through `paths.reload()`).
The cache mode and the environment variables the signature and `local.call_facts` read
are read once (`environment()`) until then as well: a serving process does not change
them, and a CUDA graph replay reads none of them. A process that changes one between
calls without `tuned.clear_cache()` gets decisions that mix the old and new values. The
FlyDSL (FHMoE's too) and MXMOE stage 2 kernels, which read the stage 2 variables
(`local.stage2_environment`) again at launch in legacy, take the plan's reading
(`mxfp4._flydsl_stage2_args`, `FlydslFhmoeGemm2.stage2_args`), so that the kernel's
mode agrees with the plan's sort (whether it zeroes the output for an atomic GEMM2,
`route_reduce`). For a change to take effect mid-run, use AITER_MOEV2_ENV_READ=call or
`tuned.clear_cache()`.

AITER_MOEV2_CALL_CACHE: unset or "1" uses the cache, "0" decides every call afresh,
"check" also decides every cache hit afresh and raises `CallCacheMismatch` where the two
differ (the tests and the GPU harnesses set it).
AITER_MOEV2_ENV_READ: unset or "once" reads them once, "call" on every call, as the
legacy code does (the GPU suites set it: their scripts change variables between calls).
Itself read once, until `clear()`.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

import dataclasses
import functools
import importlib
import inspect
import logging
import operator
import os
import threading
from operator import itemgetter

from aiter.jit.core import AITER_CONFIGS
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

from ..policy import resolve_activation_dtype
from ..shapes import get_padded_M
from . import overrides

logger = logging.getLogger("aiter")

AITER_MOEV2_CALL_CACHE = "AITER_MOEV2_CALL_CACHE"
OFF, ON, CHECK = "0", "1", "check"
AITER_MOEV2_ENV_READ = "AITER_MOEV2_ENV_READ"
ONCE, EACH_CALL = "once", "call"

# How `signature` keys a parameter (the classes of `PARAMS`; the module docstring
# describes each).
VALUE, PRESENT, WEIGHT, ROWS, EXEC = "value", "present", "weight", "rows", "exec"
KINDS = (VALUE, PRESENT, WEIGHT, ROWS, EXEC)

# Every parameter of the entry functions (`ENTRY_FUNCTIONS`), by how the signature keys it.
PARAMS = {
    "hidden_states": ROWS,
    "topk_ids": ROWS,
    "w1": WEIGHT,
    "w2": WEIGHT,
    "activation": VALUE,
    "quant_type": VALUE,
    "quant_type_a": VALUE,
    "quant_dtype_a": VALUE,
    "quant_dtype_a2": VALUE,
    "doweight_stage1": VALUE,
    "block_size_M": VALUE,
    "dtype": VALUE,
    "hidden_pad": VALUE,
    "intermediate_pad": VALUE,
    "swiglu_limit": VALUE,
    "beta": VALUE,
    "linear_beta": VALUE,
    "gate_mode": VALUE,
    "herd_topk": VALUE,
    "deterministic": VALUE,
    # `fused_moe_prepare_stage2`'s: the token count and topk its lookup keys on.
    "config_shape": VALUE,
    "expert_mask": PRESENT,
    "w1_scale": PRESENT,
    "w2_scale": PRESENT,
    "a1_scale": PRESENT,
    "a2_scale": PRESENT,
    "num_local_tokens": PRESENT,
    "bias1": PRESENT,
    "bias2": PRESENT,
    "w1_global_scale": PRESENT,
    "w2_global_scale": PRESENT,
    "post_gemm2_rms_weight": PRESENT,
    "ep_source_token_map": PRESENT,
    "stage2_scatter": PRESENT,
    "shared_w1": PRESENT,
    "shared_w2": PRESENT,
    "shared_w1_scale": PRESENT,
    "shared_w2_scale": PRESENT,
    "topk_weight": EXEC,  # its layout through `local.call_facts`
    "output": EXEC,
    "moe_sorting_dispatch_policy": EXEC,
    "splitk": EXEC,
    "herd_routed_scaling_factor": EXEC,
    "post_gemm2_rms_eps": EXEC,
    "post_gemm2_rms_zero_centered": EXEC,
    "shared_expert_id": EXEC,
    "clamp_shared": EXEC,
    "ep_arena_handle": EXEC,
    "ep_combine_input_offset": EXEC,
    "ep_slot_stride_bytes": EXEC,
    "ep_max_tokens_per_rank": EXEC,
    "ep_world_size": EXEC,
    "ep_combine_quant": EXEC,
}

# `paths.ENTRIES`: the function whose parameters a call at that entry maps.
ENTRY_FUNCTIONS = {
    "api": ("aiter.fused_moe", "fused_moe"),
    "op": ("aiter.fused_moe", "fused_moe_"),
    "fhmoe": ("aiter.fhmoe", "fhmoe_"),
    "stage2": ("aiter.fused_moe", "fused_moe_prepare_stage2"),
}

# The other `paths.ENTRIES`, decided afresh on every call: a `comm_fused` call passes
# the `_fused_moe_impl` arguments as one `moe_args` value, which no class projects; a
# `mega_gfx1250` call passes its instance, whose recv views its path's claim reads; a
# `mega_v2` or `mega_tp` call passes its instance, and its path claims by device alone.
UNCACHED_ENTRIES = frozenset({"comm_fused", "mega_gfx1250", "mega_v2", "mega_tp"})

# Where `route_to_v2` leaves `(mode, signature, Entry)` in the call for
# `LocalDispatch.run`; the signature and the entry are None where the call is not cached.
SIGNATURE = "_moev2_call_signature"


class CallCacheMismatch(RuntimeError):
    """AITER_MOEV2_CALL_CACHE=check: a cached decision differs from a fresh one."""


class _Miss:
    """What a lookup that found nothing returns (`Store.get`, `Entry.decisions`):
    not None, which a cached decision can be."""

    def __repr__(self):
        return "MISS"


MISS = _Miss()


def mode() -> str:
    return environment().mode


def _read_mode() -> str:
    raw = os.environ.get(AITER_MOEV2_CALL_CACHE, ON).strip().lower()
    if raw in (OFF, "off", "false"):
        return OFF
    return CHECK if raw == CHECK else ON


def _read_env_read() -> str:
    raw = os.environ.get(AITER_MOEV2_ENV_READ, ONCE).strip().lower()
    return EACH_CALL if raw == EACH_CALL else ONCE


def entry_params(entry) -> tuple:
    module, name = ENTRY_FUNCTIONS[entry]
    function = getattr(importlib.import_module(module), name)
    return tuple(inspect.signature(function).parameters)


def _getter(names):
    if not names:
        return lambda call: ()
    if len(names) == 1:
        name = names[0]
        return lambda call: (call[name],)
    return itemgetter(*names)


def _weight(w):
    return (
        w.dtype,
        tuple(w.shape),
        getattr(w, "is_shuffled", False),
        getattr(w, "gate_up_interleave", None),
    )


def _rows(t):
    shape = t.shape
    return t.dtype, tuple(shape[1:]), get_padded_M(shape[0])


class _Projection:
    """The parameter part of `signature` for the calls at one entry: the entry's
    parameters, grouped once by their class in `PARAMS`."""

    def __init__(self, entry, names):
        unclassified = [n for n in names if n not in PARAMS]
        if unclassified:
            raise ValueError(
                f"entry {entry!r}: parameters {unclassified} are not in "
                "call_cache.PARAMS"
            )
        self.entry = entry
        self.names = {
            kind: tuple(n for n in names if PARAMS[n] == kind) for kind in KINDS
        }
        self.values = _getter(self.names[VALUE])
        self.present = _getter(self.names[PRESENT])
        self.weights = _getter(self.names[WEIGHT])
        self.rows = _getter(self.names[ROWS])

    def __call__(self, call):
        return (
            self.values(call),
            tuple(map(_is_none, self.present(call))),
            tuple(map(_weight, self.weights(call))),
            tuple(map(_rows, self.rows(call))),
        )


_is_none = functools.partial(operator.is_, None)


_projections: dict = {}
_lock = threading.Lock()


def _projection(entry):
    if entry in UNCACHED_ENTRIES:
        return None
    try:
        return _projections[entry]
    except KeyError:
        pass
    try:
        projection = _Projection(entry, entry_params(entry))
    except ValueError as error:
        logger.warning("moev2 call cache off at entry %r: %s", entry, error)
        projection = None
    with _lock:
        return _projections.setdefault(entry, projection)


# The variables `resolve_activation_dtype` reads.
ACTIVATION_ENV = (
    "AITER_BF16_FP8_MOE_BOUND",
    "AITER_SITUV2_A8W4",
    "AITER_SITUV2_A4W4",
    "AITER_FORCE_A8W4",
)


@functools.lru_cache(maxsize=4096)
def _resolve_activation_dtype(
    env,
    quant_type,
    q_dtype_w,
    activation,
    gate_mode,
    M,
    hidden_dtype,
    has_a1_scale,
    gfx,
    interleave,
):
    return resolve_activation_dtype(
        quant_type,
        q_dtype_w,
        activation=activation,
        gate_mode=gate_mode,
        M=M,
        hidden_dtype=hidden_dtype,
        has_a1_scale=has_a1_scale,
        gfx=gfx,
        gate_up_interleave=interleave,
    )


def _activation_dtype(call, env):
    w1 = call["w1"]
    config_shape = call.get("config_shape")
    return _resolve_activation_dtype(
        env.activation,
        call["quant_type"],
        w1.dtype,
        call["activation"],
        call["gate_mode"],
        call["topk_ids"].shape[0] if config_shape is None else config_shape[0],
        call["hidden_states"].dtype,
        call["a1_scale"] is not None,
        get_gfx_runtime(),
        getattr(w1, "gate_up_interleave", None),
    )


@functools.cache
def _local():
    from ..migration import local

    return local


# The fields of `_state`, named for `describe`: what the decision reads that is
# neither a parameter nor in `local.call_facts`. legacy_grouped_gfx1250 and
# gfx942_a8w4_layout predict that the legacy code takes the call down a branch no
# v2 segment runs; the paths decline those calls (`local.legacy_grouped_gfx1250`,
# `local.gfx942_a8w4_layout`), and the two go when v2 runs those kernels.
# w1_scale_gate_up_interleave is read by the a16w4 SiTUv2 layout guard. model_key is
# the model whose overlay the tuned tables read (`tuned_table.model_key`). iod_placed:
# the weights are placed for the gfx1250 grouped kernels, which legacy refuses past
# its grouped branch (`local.iod_placed`).
STATE = (
    "arch",
    "cu_num",
    "online_tune",
    "explain",
    "legacy_grouped_gfx1250",
    "gfx942_a8w4_layout",
    "w1_scale_gate_up_interleave",
    "model_key",
    "iod_placed",
)


@dataclasses.dataclass(frozen=True)
class Environment:
    """What `route_to_v2`, `signature` and `local.call_facts` read from the
    environment, as their readers parse it: `read`, AITER_MOEV2_ENV_READ; `mode`,
    AITER_MOEV2_CALL_CACHE; `activation`, the values of `ACTIVATION_ENV`;
    `online_tune`, `explain`: `overrides.online_tune()`, `overrides.explain()`;
    `stage2`, `local.stage2_environment()`."""

    read: str
    mode: str
    activation: tuple
    online_tune: bool
    explain: bool
    stage2: tuple


def _read_environment() -> Environment:
    return Environment(
        _read_env_read(),
        _read_mode(),
        tuple(map(os.environ.get, ACTIVATION_ENV)),
        overrides.online_tune(),
        overrides.explain(),
        _local().stage2_environment(),
    )


_first_environment = functools.cache(_read_environment)


def environment() -> Environment:
    """The `Environment`, read at the first call after `clear()`, or on every call
    where that read has AITER_MOEV2_ENV_READ=call."""
    env = _first_environment()
    return env if env.read == ONCE else _read_environment()


def _read_grouped_gfx1250() -> tuple:
    from ..segments import grouped_gfx1250

    return grouped_gfx1250.enabled(), grouped_gfx1250.arch_named()


_first_grouped_gfx1250 = functools.cache(_read_grouped_gfx1250)


def grouped_gfx1250() -> tuple:
    """`grouped_gfx1250.enabled()` and `arch_named()`, read as `environment()` is, at
    the first call that asks (they import the grouped gfx1250 kernels)."""
    if _first_environment().read == ONCE:
        return _first_grouped_gfx1250()
    return _read_grouped_gfx1250()


def _state(call, env):
    return (
        get_gfx_runtime(),
        get_cu_num(),
        env.online_tune,
        env.explain,
        _local().legacy_grouped_gfx1250(call),
        _local().gfx942_a8w4_layout(call),
        getattr(call["w1_scale"], "gate_up_interleave", None),
        AITER_CONFIGS.model_key,
        _local().iod_placed(call),
    )


def signature(call, entry):
    """The key of everything v2's decision for `call` at `entry` reads, or None where
    the call cannot be keyed (decide it afresh)."""
    projection = _projection(entry)
    if projection is None:
        return None
    env = environment()
    try:
        key = (
            entry,
            projection(call),
            _activation_dtype(call, env),
            _state(call, env),
            _local().call_facts(call),
        )
        hash(key)
    except (
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
        RuntimeError,
        ZeroDivisionError,
    ):
        return None
    return key


def describe(key) -> dict:
    """`signature`'s key by field name, for error messages."""
    entry, (values, present, weights, rows), act_dtype, state, facts = key
    names = _projections[entry].names
    fields = {"entry": entry}
    fields.update(zip(names[VALUE], values))
    fields.update((f"{n} is None", v) for n, v in zip(names[PRESENT], present))
    fields.update(zip(names[WEIGHT], weights))
    fields.update(zip(names[ROWS], rows))
    fields["activation dtype"] = act_dtype
    fields.update(zip(STATE, state))
    fields["call facts"] = facts
    return fields


class Entry:
    """What is cached for one signature: `path`, the path `route_to_v2` picks (None:
    no path claims the call, and the legacy code runs it), and `decisions`, the
    dispatch decisions of `LocalDispatch.run`, by dispatcher and forced arguments,
    filled as the path runs. Not `ranking.Entry`, an entry of the default ranking
    table."""

    __slots__ = ("decisions", "path")

    def __init__(self, path):
        self.path = path
        self.decisions = {}


class Store:
    """The call cache: an `Entry` per signature (`paths._ROUTES` is the one store).
    `get` gives `MISS` for an absent signature or for None (a call that cannot be
    keyed), and `put` ignores None. `clear()` empties every store. Bounded: full,
    it starts over."""

    def __init__(self, maxsize=4096):
        self.maxsize = maxsize
        self._data = {}
        _STORES.append(self)

    def get(self, key):
        if key is None:
            return MISS
        return self._data.get(key, MISS)

    def put(self, key, value):
        if key is None:
            return
        if len(self._data) >= self.maxsize:
            self._data.clear()
        self._data[key] = value

    def clear(self):
        self._data.clear()

    def values(self):
        return list(self._data.values())


# Every `Store`, for `clear()`.
_STORES: list = []


def clear():
    for store in _STORES:
        store.clear()
    _resolve_activation_dtype.cache_clear()
    _first_environment.cache_clear()
    _first_grouped_gfx1250.cache_clear()


def _differences(cached, fresh):
    if (
        dataclasses.is_dataclass(cached)
        and type(cached) is type(fresh)
        and not isinstance(cached, type)
    ):
        return {
            f.name: (getattr(cached, f.name), getattr(fresh, f.name))
            for f in dataclasses.fields(cached)
            if getattr(cached, f.name) != getattr(fresh, f.name)
        }
    return {"decision": (cached, fresh)}


def check(key, what, cached, fresh):
    """AITER_MOEV2_CALL_CACHE=check: raise unless `fresh` equals `cached`."""
    if cached is fresh or cached == fresh:
        return
    differences = "; ".join(
        f"{name}: cached {c!r}, fresh {f!r}"
        for name, (c, f) in _differences(cached, fresh).items()
    )
    signature_key, *forced = key if what == "dispatch" else (key,)
    raise CallCacheMismatch(
        f"moev2 call cache: the cached {what} decision differs from a fresh one "
        f"({differences}) for the signature {describe(signature_key)}"
        + (f" with {forced[0]}" if forced else "")
        + ". Something the decision reads is missing from call_cache.signature."
    )
