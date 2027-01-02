# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The aiter.moev2 call cache (`aiter/moev2/dispatch/call_cache.py`) on the CPU.

The signature classifies every entry parameter, reads every environment variable and
state the decision reads per call, and calls that share a signature get one decision;
a cache hit skips the decision only, and AITER_MOEV2_CALL_CACHE=check catches a
signature that misses an input.

NOTE: part of the aiter.moev2 migration (under active development, not graduated).
Please coordinate changes with the moev2 owners (@qli88). See aiter/moev2/README.md.
"""

import contextlib
import dataclasses
import inspect
import itertools
import logging
import os
import pathlib
import sys

import pytest
import torch

import aiter.fused_moe as legacy
from aiter import ActivationType, QuantType, dtypes
from aiter.fhmoe import fhmoe_
from aiter.moev2 import api, envs, paths, policy
from aiter.moev2.dispatch import call_cache, tuned
from aiter.moev2.execute import executor
from aiter.ops.flydsl.moe_common import GateMode
from aiter.presorted_moe import register_presorted_moe

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

MODE = call_cache.AITER_MOEV2_CALL_CACHE
TOKENS = (1, 31, 32, 33, 200, 255, 256, 257, 1024, 5000)


@pytest.fixture(autouse=True)
def _all_paths_on_gfx950(monkeypatch):
    from moe_dispatch import arch_sim

    monkeypatch.setenv(envs.AITER_MOEV2, "on")
    monkeypatch.setenv(MODE, "check")
    for name in ("AITER_ONLINE_TUNE", "AITER_MOE_EXPLAIN", "AITER_USE_GROUPED_GEMM"):
        monkeypatch.delenv(name, raising=False)
    with arch_sim.simulated_arch("gfx950"):
        tuned.clear_cache()
        yield
    monkeypatch.undo()
    tuned.clear_cache()


def _with_defaults(function, **arguments):
    call = {
        name: param.default
        for name, param in inspect.signature(function).parameters.items()
        if param.default is not inspect.Parameter.empty
    }
    call.update(arguments)
    return call


def _weights(w_dtype, experts, model_dim, inter_dim, shuffled=True):
    packed = {dtypes.fp4x2: 2, dtypes.i4x2: 2, torch.uint32: 8}.get(w_dtype, 1)
    w1 = torch.empty(experts, 2 * inter_dim, model_dim // packed, dtype=w_dtype)
    w2 = torch.empty(experts, model_dim, inter_dim // packed, dtype=w_dtype)
    w1.is_shuffled = w2.is_shuffled = shuffled
    return w1, w2


def _op_call(
    quant_type,
    w_dtype,
    tokens=64,
    activation=ActivationType.Silu,
    gate_mode=GateMode.SEPARATED,
    shape=(256, 128, 8, 2),
    **changes,
):
    model_dim, inter_dim, experts, topk = shape
    w1, w2 = _weights(w_dtype, experts, model_dim, inter_dim)
    scaled = quant_type != QuantType.No
    call = _with_defaults(
        legacy.fused_moe_,
        hidden_states=torch.empty(tokens, model_dim, dtype=dtypes.bf16),
        w1=w1,
        w2=w2,
        topk_weight=torch.empty(tokens, topk),
        topk_ids=torch.zeros(tokens, topk, dtype=torch.int32),
        w1_scale=torch.empty(1) if scaled else None,
        w2_scale=torch.empty(1) if scaled else None,
        activation=activation.value,
        quant_type=quant_type.value,
        gate_mode=gate_mode.value,
    )
    call.update(changes)
    return call


def _fhmoe_call(tokens=64, gate_mode=GateMode.INTERLEAVE, w_dtype=None):
    experts, model_dim, inter_dim, topk = 9, 256, 128, 3
    w1, w2 = _weights(w_dtype or dtypes.fp4x2, experts, model_dim, inter_dim)
    return _with_defaults(
        fhmoe_,
        hidden_states=torch.empty(tokens, model_dim, dtype=dtypes.bf16),
        w1=w1,
        w2=w2,
        topk_weight=torch.empty(tokens, topk),
        topk_ids=torch.zeros(tokens, topk, dtype=torch.int32),
        w1_scale=torch.empty(1),
        w2_scale=torch.empty(1),
        activation=ActivationType.Silu.value,
        quant_type=QuantType.per_1x32.value,
        gate_mode=gate_mode.value,
        shared_expert_id=experts - 1,
    )


def test_an_fhmoe_call_raises_over_the_legacy_table_it_reads(monkeypatch):
    """An FHMoE call without a dedicated table (`fhmoe.config_file`) reads the main
    table, as legacy does: AITER_CONFIG_FMOE makes v2 raise for it and AITER_CONFIG_FHMOE
    does not; for a call with the dedicated table, the reverse. With
    AITER_MOEV2_TUNED_TABLE set too, it raises naming both, for the same variables
    only."""
    from aiter.moev2.migration import fhmoe

    monkeypatch.delenv("AITER_BYPASS_TUNE_CONFIG", raising=False)
    path, main = fhmoe.PATH, _fhmoe_call()
    # The shipped table's MXFP8 shape; `config_file` reads the shapes and dtypes only.
    experts, model_dim, inter_dim, topk = 257, 6144, 256, 9
    dedicated = {
        **_fhmoe_call(w_dtype=dtypes.fp8),
        "hidden_states": torch.empty(64, model_dim, dtype=dtypes.bf16, device="meta"),
        "w1": torch.empty(
            experts, 2 * inter_dim, model_dim, dtype=dtypes.fp8, device="meta"
        ),
        "w2": torch.empty(
            experts, model_dim, inter_dim, dtype=dtypes.fp8, device="meta"
        ),
        "topk_ids": torch.empty(64, topk, dtype=torch.int32, device="meta"),
    }
    assert fhmoe.config_file(main, GateMode.INTERLEAVE) is None
    assert fhmoe.config_file(dedicated, GateMode.INTERLEAVE) is not None
    assert [fhmoe.tuned_tables(c) for c in (main, dedicated)] == [
        paths.FMOE,
        paths.FHMOE,
    ]
    for name in envs.LEGACY_TUNED_TABLES:
        monkeypatch.delenv(name, raising=False)
    envs.reload()
    assert paths._unless_handed_back(path, main) is path
    assert paths._unless_handed_back(path, dedicated) is path
    for name, read, unread in (
        ("AITER_CONFIG_FHMOE", dedicated, main),
        ("AITER_CONFIG_FMOE", main, dedicated),
    ):
        monkeypatch.setenv(name, "/legacy.csv")
        envs.reload()
        assert paths._unless_handed_back(path, unread) is path
        with pytest.raises(ValueError, match=f"{name} set: .*AITER_MOEV2_TUNED_TABLE"):
            paths._unless_handed_back(path, read)
        monkeypatch.setenv(envs.AITER_MOEV2_TUNED_TABLE, "/user.csv")
        monkeypatch.setenv(envs.AITER_MOEV2_TUNED_TABLE_MODE, "override")
        envs.reload()
        assert paths._unless_handed_back(path, unread) is path
        with pytest.raises(ValueError, match="are both set"):
            paths._unless_handed_back(path, read)
        for variable in (name, envs.AITER_MOEV2_TUNED_TABLE):
            monkeypatch.delenv(variable)
        monkeypatch.delenv(envs.AITER_MOEV2_TUNED_TABLE_MODE)
        envs.reload()


def _calls(tokens=64):
    """`(entry, call)`: calls each local path and FHMoE claims, and some no path does."""
    fp4, fp8, i8 = dtypes.fp4x2, dtypes.fp8, dtypes.i8
    swiglu = ActivationType.Swiglu
    op = [
        _op_call(QuantType.per_Tensor, fp8, tokens),
        _op_call(QuantType.per_Tensor, i8, tokens),
        _op_call(QuantType.No, dtypes.bf16, tokens),
        _op_call(QuantType.per_Token, fp8, tokens),
        _op_call(QuantType.per_Token, i8, tokens),
        _op_call(QuantType.per_Token, torch.uint32, tokens),
        _op_call(QuantType.per_1x128, fp8, tokens, shape=(256, 256, 8, 2)),
        _op_call(QuantType.per_1x32, fp4, tokens),
        _op_call(QuantType.per_1x32, fp4, tokens, activation=swiglu),
        _op_call(QuantType.per_1x32, fp4, tokens, activation=ActivationType.Situv2),
        _op_call(QuantType.per_1x32, fp4, tokens, quant_dtype_a=fp8),
        _op_call(
            QuantType.per_1x32,
            fp4,
            tokens,
            swiglu,
            GateMode.INTERLEAVE,
            block_size_M=32,
        ),
        _op_call(QuantType.per_1x32, dtypes.i4x2, tokens),
        _op_call(QuantType.per_1x32, fp8, tokens),
        _op_call(QuantType.per_1x32, fp8, tokens, activation=swiglu, swiglu_limit=7.0),
        _op_call(QuantType.per_Tensor, fp8, tokens, bias1=torch.empty(1)),
        _op_call(QuantType.per_Tensor, fp8, tokens, herd_topk=4),
    ]
    fhmoe = [
        _fhmoe_call(tokens),
        _fhmoe_call(tokens, GateMode.SEPARATED),
        _fhmoe_call(tokens, w_dtype=dtypes.fp8),
    ]
    return [("op", c) for c in op] + [("fhmoe", c) for c in fhmoe]


def _forced(path, call):
    if path.name != "fhmoe":
        return (None, None)
    from aiter.moev2.migration import fhmoe

    gate_mode = GateMode(call["gate_mode"])
    q_dtype_a = dtypes.fp8 if gate_mode == GateMode.INTERLEAVE else dtypes.fp4x2
    return q_dtype_a, fhmoe.config_file(call, gate_mode)


def _local(path):
    import importlib

    return importlib.import_module(f"aiter.moev2.migration.{path.name}").LOCAL


def _decide(entry, call):
    """`(path, decision)` as `route_to_v2` and `LocalDispatch.run` decide afresh."""
    path = paths._route(call, entry)
    if path is None:
        return None, None
    if path.name == "fhmoe":
        from aiter.moev2.migration import fhmoe

        call = {**call, **fhmoe._OP_DEFAULTS}
    try:
        decision = _local(path)._decide(call, _forced(path, call))
    except Exception as error:  # noqa: BLE001 - raising is a decision too
        decision = (type(error), str(error))
    return path, decision


def test_every_entry_parameter_has_one_class():
    assert not set(call_cache.ENTRY_FUNCTIONS) & call_cache.UNCACHED_ENTRIES
    assert set(call_cache.ENTRY_FUNCTIONS) | call_cache.UNCACHED_ENTRIES == set(
        paths.ENTRIES
    )
    assert set(call_cache.PARAMS.values()) <= set(call_cache.KINDS)
    seen = set()
    for entry in call_cache.ENTRY_FUNCTIONS:
        params = call_cache.entry_params(entry)
        assert not set(params) - set(call_cache.PARAMS), entry
        names = call_cache._projection(entry).names
        assert sorted(n for kind in names.values() for n in kind) == sorted(params)
        seen.update(params)
    assert not set(call_cache.PARAMS) - seen, "PARAMS names no entry parameter"


def test_comm_fused_calls_are_not_cached():
    call = {"runtime": object(), "moe_args": ()}
    assert call_cache.signature(call, "comm_fused") is None


def _changed(name, value, kind):
    if kind == call_cache.EXEC:
        return object()
    if kind == call_cache.PRESENT:
        return torch.empty(1) if value is None else None
    if kind == call_cache.WEIGHT:
        flipped = torch.empty_like(value)
        flipped.is_shuffled = not value.is_shuffled
        return flipped
    if kind == call_cache.ROWS:
        return torch.empty(value.shape[0], value.shape[1] + 1, dtype=value.dtype)
    if isinstance(value, bool):
        return not value
    if isinstance(value, torch.dtype):
        return dtypes.fp16 if value != dtypes.fp16 else dtypes.bf16
    if name == "gate_mode":
        interleave = GateMode(value) == GateMode.INTERLEAVE
        return (GateMode.SEPARATED if interleave else GateMode.INTERLEAVE).value
    return 1 if value is None else value + 1


@pytest.mark.parametrize("entry", ["op", "fhmoe"])
def test_the_signature_keys_each_parameter_by_its_class(entry):
    call = dict(_calls()[0 if entry == "op" else -1][1])
    key = call_cache.signature(call, entry)
    assert key is not None
    for name in call_cache.entry_params(entry):
        kind = call_cache.PARAMS[name]
        changed = {**call, name: _changed(name, call[name], kind)}
        assert (call_cache.signature(changed, entry) == key) == (
            kind == call_cache.EXEC
        ), (name, kind)
    rows = {"hidden_states", "topk_ids"}
    for tokens, same in ((33, True), (65, False)):
        resized = {
            **call,
            **{
                n: torch.empty(tokens, *call[n].shape[1:], dtype=call[n].dtype)
                for n in rows
            },
        }
        assert (call_cache.signature(resized, entry) == key) == same, tokens


def test_calls_with_one_signature_get_one_decision():
    """What check mode verifies per hit, over the token buckets, the activation-dtype
    bounds and execution-only arguments of every path."""
    exec_changes = {
        "topk_weight": torch.ones(1),
        "moe_sorting_dispatch_policy": 1,
        "splitk": 4,
        "herd_routed_scaling_factor": 2.0,
        "output": torch.empty(1),
        "clamp_shared": False,
        "shared_expert_id": 0,
    }
    decisions = {}
    shared = 0
    for tokens in TOKENS:
        for entry, call in _calls(tokens):
            params = call_cache.entry_params(entry)
            changes = {k: v for k, v in exec_changes.items() if k in params}
            for variant in (call, {**call, **changes}):
                key = call_cache.signature(variant, entry)
                assert key is not None
                decision = _decide(entry, variant)
                if key in decisions:
                    shared += 1
                    assert decisions[key] == decision, call_cache.describe(key)
                decisions[key] = decision
    assert shared > len(decisions)
    routed = {d[0].name for d in decisions.values() if d[0] is not None}
    assert routed >= {"a8w8_pt", "a8w8_ptok", "a4w4", "a16w4", "a8w4", "fhmoe"}


@contextlib.contextmanager
def _env_reads():
    reads = set()
    getitem = os._Environ.__getitem__

    def recording(self, key):
        reads.add(key)
        return getitem(self, key)

    os._Environ.__getitem__ = recording
    try:
        yield reads
    finally:
        os._Environ.__getitem__ = getitem


@pytest.mark.parametrize("tokens", [32, 300])
def test_the_signature_reads_each_variable_the_decision_reads_per_call(
    monkeypatch, tokens
):
    """A variable the dispatch caches read on a miss is frozen until `clear_cache()`
    anyway; one read on every decision must be read for the signature too, which reads
    them once until `call_cache.clear()`."""
    monkeypatch.setenv("AITER_USE_GROUPED_GEMM", "0")
    for entry, call in _calls(tokens):
        _decide(entry, call)
        with _env_reads() as decided:
            _decide(entry, call)
        call_cache.clear()
        with _env_reads() as keyed:
            call_cache.signature(call, entry)
        assert decided <= keyed, (entry, sorted(decided - keyed))
        with _env_reads() as again:
            call_cache.signature(call, entry)
        assert not again, (entry, sorted(again))


def test_the_activation_memo_keys_each_variable_the_policy_reads():
    from aiter.moev2.policy import resolve_activation_dtype

    weights = (dtypes.fp4x2, dtypes.fp8, dtypes.i4x2, dtypes.bf16, torch.uint32)
    with _env_reads() as reads:
        for quant_type, w, activation, gate_mode, gfx, M in itertools.product(
            QuantType.__members__.values(),
            weights,
            ActivationType.__members__.values(),
            GateMode,
            ("gfx942", "gfx950", "gfx1250"),
            (None, 1, 1 << 16),
        ):
            resolve_activation_dtype(
                quant_type, w, activation=activation, gate_mode=gate_mode, M=M, gfx=gfx
            )
    assert reads == set(call_cache.ACTIVATION_ENV), sorted(
        reads ^ set(call_cache.ACTIVATION_ENV)
    )


def test_the_activation_memo_follows_its_variables(monkeypatch):
    call = _op_call(
        QuantType.per_1x32,
        dtypes.fp4x2,
        300,
        ActivationType.Swiglu,
        GateMode.INTERLEAVE,
    )
    monkeypatch.setattr(call_cache, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setenv("AITER_BF16_FP8_MOE_BOUND", "256")
    call_cache.clear()
    assert call_cache._activation_dtype(call, call_cache.environment()) == dtypes.fp8
    monkeypatch.setenv("AITER_BF16_FP8_MOE_BOUND", "1024")
    assert call_cache._activation_dtype(call, call_cache.environment()) == dtypes.fp8
    call_cache.clear()
    assert call_cache._activation_dtype(call, call_cache.environment()) == dtypes.bf16


def test_env_read_call_reads_the_environment_on_every_call(monkeypatch):
    entry, call = _calls()[0]
    monkeypatch.setenv(call_cache.AITER_MOEV2_ENV_READ, call_cache.EACH_CALL)
    call_cache.clear()
    key = call_cache.signature(call, entry)
    with monkeypatch.context() as env:
        env.setenv("AITER_FLYDSL_STAGE2_FP8", "1")
        assert call_cache.signature(call, entry) != key
    assert call_cache.signature(call, entry) == key
    monkeypatch.setenv("AITER_USE_GROUPED_GEMM", "0")
    _decide(entry, call)
    with _env_reads() as decided:
        _decide(entry, call)
    with _env_reads() as keyed:
        call_cache.signature(call, entry)
    assert decided <= keyed, sorted(decided - keyed)


def test_state_the_decision_reads_is_in_the_signature(monkeypatch):
    from moe_dispatch import arch_sim

    entry, call = _calls()[0]
    key = call_cache.signature(call, entry)
    # The stage 2 environment variables legacy reads on every call (`MoeProblem.call`).
    for name, value in (
        ("AITER_FLYDSL_FORCE_REDUCE", "1"),
        ("AITER_FLYDSL_STAGE2_FP8", "1"),
        ("AITER_MXFP4_INTERMEDIATE", "1"),
        ("AITER_OPUS_STAGE2_FP8", "0"),
    ):
        with monkeypatch.context() as env:
            env.setenv(name, value)
            assert call_cache.signature(call, entry) == key, name
            call_cache.clear()
            assert call_cache.signature(call, entry) != key, name
        call_cache.clear()
        assert call_cache.signature(call, entry) == key
    register_presorted_moe({"M": 2})
    try:
        assert call_cache.signature(call, entry) != key
        assert paths.route_to_v2(dict(call), entry) is None
    finally:
        register_presorted_moe(None)
    assert paths.route_to_v2(dict(call), entry).name == "a8w8_pt"
    with arch_sim.simulated_arch("gfx942"):
        assert call_cache.signature(call, entry) != key
    # Weights relaid for the gfx942 a8w4 ASM kernel: legacy raises unless it runs.
    for name in ("w1", "w1_scale"):
        relaid = call[name].clone()
        relaid.a8w4_gfx942_layout = True
        tagged = {**call, name: relaid}
        assert call_cache.signature(tagged, entry) != key, name
        assert paths.route_to_v2(dict(tagged), entry) is None, name


def _stub_path(claims):
    return paths.Path(name="a16w16", claims=claims, run=lambda call: "ran", entry="op")


def test_check_mode_raises_where_the_signature_misses_an_input(monkeypatch):
    stub = _stub_path(lambda call: call["splitk"] == 0)
    monkeypatch.setattr(paths, "active", lambda: (stub,))
    call = _calls()[0][1]
    assert paths.route_to_v2(dict(call), "op") is stub
    with pytest.raises(
        call_cache.CallCacheMismatch, match=r"route decision differs .*'entry': 'op'"
    ):
        paths.route_to_v2({**call, "splitk": 1}, "op")
    # What check mode guards against: the hit the default mode returns.
    monkeypatch.setenv(MODE, "1")
    call_cache.clear()
    assert paths.route_to_v2(dict(call), "op") is stub
    assert paths.route_to_v2({**call, "splitk": 1}, "op") is stub
    monkeypatch.setenv(MODE, "0")
    call_cache.clear()
    assert paths.route_to_v2({**call, "splitk": 1}, "op") is None


def _stub_execution(monkeypatch):
    monkeypatch.setattr(executor, "run", lambda *a, **k: "ran")


def test_check_mode_compares_the_dispatch_decision(monkeypatch):
    from aiter.moev2.migration import a8w8_pt

    _stub_execution(monkeypatch)
    entry, call = _calls()[0]
    path = paths.route_to_v2(call, entry)
    assert path is a8w8_pt.PATH and path.run(call) == "ran"
    decide = a8w8_pt.LOCAL._decide
    monkeypatch.setattr(
        a8w8_pt.LOCAL,
        "_decide",
        lambda c, f, cells=None: dataclasses.replace(
            decide(c, f, cells), q_dtype_a=dtypes.bf16
        ),
    )
    again = dict(_calls()[0][1])
    assert paths.route_to_v2(again, entry) is path
    with pytest.raises(call_cache.CallCacheMismatch, match=r"q_dtype_a: cached"):
        path.run(again)


@pytest.mark.parametrize("mode", ["1", "check", "0"])
def test_a_hit_skips_only_the_decision(monkeypatch, mode):
    from aiter.moev2.migration import a8w8_pt, local

    monkeypatch.setenv(MODE, mode)
    _stub_execution(monkeypatch)
    counts = dict.fromkeys(("why_not", "decide", "prepared", "emitted"), 0)

    def counting(name, function):
        def wrapper(*args, **kwargs):
            counts[name] += 1
            return function(*args, **kwargs)

        return wrapper

    monkeypatch.setattr(local, "why_not", counting("why_not", local.why_not))
    monkeypatch.setattr(
        a8w8_pt.LOCAL, "_decide", counting("decide", a8w8_pt.LOCAL._decide)
    )
    prologue = executor.prologue

    def counting_prologue(call, quant_remap, prepare=True, derived=None):
        counts["prepared"] += prepare
        return prologue(call, quant_remap, prepare=prepare, derived=derived)

    monkeypatch.setattr(executor, "prologue", counting_prologue)
    dispatch = a8w8_pt.LOCAL.dispatch

    def counting_dispatch(*args, emit=True, cells=None):
        counts["emitted"] += emit
        return dispatch(*args, emit=emit, cells=cells)

    monkeypatch.setattr(a8w8_pt.LOCAL, "dispatch", counting_dispatch)
    for _ in range(3):
        call = dict(_calls()[0][1])
        assert paths.route_to_v2(call, "op").run(call) == "ran"
    decided = {"1": 1, "check": 3, "0": 3}[mode]
    assert counts["decide"] == decided
    assert counts["why_not"] == (1 if mode == "1" else 3)
    assert counts["prepared"] == 3
    assert counts["emitted"] == (1 if mode != "0" else 3)


def test_declines_are_cached_and_clear_cache_forgets(monkeypatch):
    from aiter.moev2.migration import a8w8_pt

    monkeypatch.setenv(MODE, "1")
    monkeypatch.setattr(
        a8w8_pt.LOCAL, "_decide", lambda c, f, cells=None: paths.DECLINED
    )
    for _ in range(2):
        call = dict(_calls()[0][1])
        assert paths.route_to_v2(call, "op").run(call) is paths.DECLINED
    [entry] = paths._ROUTES.values()
    assert entry.path is a8w8_pt.PATH
    assert entry.decisions == {(a8w8_pt.LOCAL, (None, None), None): paths.DECLINED}
    tuned.clear_cache()
    assert not paths._ROUTES.values()
    paths.route_to_v2(dict(_calls()[0][1]), "op")
    paths.reload()
    assert not paths._ROUTES.values()


def test_a_route_decided_across_a_reload_is_not_cached(monkeypatch):
    monkeypatch.setenv(MODE, "1")
    selection = []

    def replaced_meanwhile(call):
        selection[:] = [replacement]
        paths.reload()
        return True

    replaced = _stub_path(replaced_meanwhile)
    replacement = _stub_path(lambda call: True)
    selection.append(replaced)
    monkeypatch.setattr(paths, "active", lambda: tuple(selection))
    call = _calls()[0][1]
    assert paths.route_to_v2(dict(call), "op") is replaced
    assert not paths._ROUTES.values()
    assert paths.route_to_v2(dict(call), "op") is replacement


def test_calls_the_signature_cannot_key_are_decided_afresh():
    entry, call = _calls()[0]
    unhashable = {**call, "block_size_M": [32]}
    assert call_cache.signature(unhashable, entry) is None
    paths.route_to_v2(unhashable, entry)
    assert unhashable[call_cache.SIGNATURE] == ("check", None, None)
    assert not paths._ROUTES.values()
    del call["dtype"]
    assert call_cache.signature(call, entry) is None


def test_an_unclassified_parameter_turns_the_cache_off_at_its_entry(
    monkeypatch, caplog
):
    params = {k: v for k, v in call_cache.PARAMS.items() if k != "splitk"}
    monkeypatch.setattr(call_cache, "PARAMS", params)
    monkeypatch.setattr(call_cache, "_projections", {})
    # caplog listens on the root logger; aiter's logger does not propagate.
    monkeypatch.setattr(logging.getLogger("aiter"), "propagate", True)
    with caplog.at_level(logging.WARNING, logger="aiter"):
        assert call_cache.signature(_calls()[0][1], "op") is None
    assert "['splitk'] are not in call_cache.PARAMS" in caplog.text


def test_rows_split_a_bucket_at_a_tier(monkeypatch):
    # A shape with a 3584 tier row keys 3000 rows on it and 4000 rows on the 4096 bucket:
    # one shared decision would run one of them on the other's row.
    monkeypatch.setattr(tuned, "_all_tiers", lambda: [3584])
    rows = [call_cache._rows(torch.empty(m, 8, device="meta")) for m in (3000, 4000)]
    assert rows[0] != rows[1]
    assert rows[0] == call_cache._rows(torch.empty(3584, 8, device="meta"))
    assert rows[1] == call_cache._rows(torch.empty(4096, 8, device="meta"))


def test_dispatch_key_keys_on_a_tier(monkeypatch):
    dims = (256, 128, 8, 2)  # 3000 rows of dims with a 3584 tier row key on it
    monkeypatch.setattr(tuned, "_shape_tiers", lambda: {dims: ((3584,), None)})
    monkeypatch.setattr(tuned, "_tiers", lambda shape: (3584,))
    call = _op_call(QuantType.per_1x32, dtypes.fp4x2, 3000, shape=dims)
    c = executor.prologue(call, policy.quant_remap, prepare=False)
    assert api.dispatch_key(c)[0][0] == 3584
