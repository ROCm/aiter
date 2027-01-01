# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU tests of the `comm_fused` path and `comm_fused.stage2_rs` (stub runners).

The legacy `CommFusedMoeRuntime.run` runs with `_fused_moe_impl` replaced by a stub that
calls its `_stage2_override` on fixed stage 2 arguments; v2's `prepare_call`, `launch`
and `finish` run on the same ones. Both must pad the same call, hand the runner the same
arguments in the same order, return the same rows and raise the same errors. On a GPU,
a Direct runner and a Megakernel or Window one, stubbed on one rank, run the real
kernels of formats other than a8w4.
The TP8 runs are in tests/moe_dispatch/comm_fused_differential.py.
"""

import dataclasses
from types import SimpleNamespace

import pytest
import torch
from moe_dispatch.differential import moev2_mode

import aiter.fused_moe as legacy_fused_moe
from aiter import QuantType
from aiter.moev2 import engine as engine_mod
from aiter.moev2.dispatch.ops import Op
from aiter.moev2.dispatch.plan import MoePlan, SegmentChoice
from aiter.moev2.migration import comm_fused, local
from aiter.moev2.segments import comm_fused as stage2_rs
from aiter.moev2.segments.base import MemoryNeed, Params, Segment
from aiter.ops.comm_fused_moe_runtime import CommFusedMoeRuntime

MODEL_DIM, TOPK, TP = 8, 2, 4


@dataclasses.dataclass(frozen=True)
class _Shape:
    tp_size: int = TP
    add_shared: bool = True


@dataclasses.dataclass(frozen=True)
class _Config:
    m: int
    output_rows: int
    requires_exact_m: bool = False
    shape: _Shape = _Shape()


class _Runner:
    """Records what the runtime hands it; returns a fresh output each call."""

    def __init__(self, config, log, *, rank=1, direct=False, ragged=False):
        self.config, self.rank, self.log = config, rank, log
        self.supports_ragged_m = ragged
        self.supports_external_reuse_sync = direct
        self.requires_reuse_wait_before_stage2_write = direct
        self._destination = (
            torch.zeros(config.m, MODEL_DIM, dtype=torch.bfloat16) if direct else None
        )
        self.output = torch.zeros(config.output_rows, MODEL_DIM, dtype=torch.bfloat16)

    @property
    def stage2_destination(self):
        return self._destination

    def wait_for_stage2_destination_reuse(self):
        self.log.append(("reuse_wait",))

    def prepare_padded_shared_partial(self, shared, rows):
        self.log.append(("pad_shared", tuple(shared.shape), rows))
        padded = shared.new_zeros((self.config.m, MODEL_DIM))
        padded[:rows].copy_(shared)
        return padded

    def prepare_shared_partial(self, shared):
        self.log.append(("shared", tuple(shared.shape)))
        return shared

    def __call__(self, **kwargs):
        shared = kwargs.pop("shared_partial")
        join = kwargs.pop("before_shared_add")
        if join is not None:
            join()
        self.log.append(
            (
                "runner",
                None if shared is None else shared.float().sum().item(),
                sorted(kwargs),
                {k: v for k, v in kwargs.items() if isinstance(v, (int, bool))},
                kwargs["stage2_args"],
                kwargs["stage2_kwargs"],
            )
        )
        return self.output + 1


class _Runners:
    def __init__(self, configs, log):
        self.configs = configs
        self.instances = {m: _Runner(c, log) for m, c in configs.items()}

    def __getitem__(self, m):
        return self.instances[m]

    def __contains__(self, m):
        return m in self.configs

    def output_rows_for(self, bucket, rows):
        return stage2_rs.output_rows_for(self.configs, bucket, rows)


_CONFIGS = {
    1: _Config(1, 1),
    2: _Config(2, 2),
    4: _Config(4, 4),
    64: _Config(64, 64 // TP, requires_exact_m=True),
    128: _Config(128, 128 // TP),
}


def _runners(log, bucket=None, **runner_kw):
    """The stub runner set; the runner of `bucket` built with `runner_kw`."""
    runners = _Runners(_CONFIGS, log)
    if bucket is not None:
        runners.instances[bucket] = _Runner(_CONFIGS[bucket], log, **runner_kw)
    return runners


def _moe_args(rows, **extra):
    g = torch.Generator().manual_seed(rows)
    return {
        "hidden_states": torch.randn(rows, MODEL_DIM, generator=g).bfloat16(),
        "w1": None,
        "w2": None,
        "topk_weight": torch.rand(rows, TOPK, generator=g),
        "topk_ids": torch.randint(0, 8, (rows, TOPK), generator=g, dtype=torch.int32),
        **extra,
    }


_STAGE2_ARGS = ("a2", None, "w2", "ids", "experts", "num_valid", "moe_out", TOPK)
_STAGE2_KWARGS = {"block_m": 32}


def _ordinary_stage2(*args, **kwargs):
    raise AssertionError("the runner replaces the ordinary stage 2")


def _legacy(monkeypatch, runners, moe_args, **run_kw):
    """`CommFusedMoeRuntime.run` with a stub `_fused_moe_impl`: what that was called
    with, and the result or the exception."""
    seen = {}

    def impl(**kwargs):
        override = kwargs.pop("_stage2_override")
        seen.update(kwargs)
        return override(
            ordinary_stage2=_ordinary_stage2,
            stage2_args=_STAGE2_ARGS,
            stage2_kwargs=_STAGE2_KWARGS,
        )

    monkeypatch.setattr(legacy_fused_moe, "_fused_moe_impl", impl)
    run_kw.setdefault("shared_partial", None)
    try:
        out = CommFusedMoeRuntime(runners=runners).run(**run_kw, **moe_args)
    except Exception as exc:  # noqa: BLE001
        return seen, exc
    return seen, out


def _v2(runners, moe_args, **run_kw):
    run_kw.setdefault("shared_partial", None)
    try:
        padded, fused = stage2_rs.prepare_call(runners, moe_args, **run_kw)
        stage2_rs.wait_for_reuse(fused)
        out = stage2_rs.launch(
            fused,
            ordinary_stage2=_ordinary_stage2,
            stage2_args=_STAGE2_ARGS,
            stage2_kwargs=_STAGE2_KWARGS,
        )
    except Exception as exc:  # noqa: BLE001
        return {}, exc
    return padded, stage2_rs.finish(fused, out)


def _shared(rows, value=1.0):
    return torch.full((rows, MODEL_DIM), value, dtype=torch.bfloat16)


_JOINS: list = []


def _join():
    _JOINS.append(1)


# name: (rows, extra fused_moe arguments, run arguments, the runner set's override)
_CASES = {
    "exact bucket, shared": (4, {}, lambda: {"shared_partial": _shared(4)}, {}),
    "padded 3 to 4, shared for rows": (
        3,
        {},
        lambda: {"before_stage2_for_rows": lambda rows: _shared(3, rows)},
        {},
    ),
    "padded, full-bucket shared": (3, {}, lambda: {"shared_partial": _shared(4)}, {}),
    "padded, producer joined once": (
        3,
        {},
        lambda: {"before_stage2": lambda: _shared(3), "before_shared_add": _join},
        {},
    ),
    "no shared": (2, {}, dict, {}),
    "expert mask": (
        2,
        {"expert_mask": torch.ones(8)},
        lambda: {"shared_partial": _shared(2)},
        {},
    ),
    "routes may be missing": (
        2,
        {},
        lambda: {"shared_partial": _shared(2), "routes_may_be_missing": True},
        {},
    ),
    "both producers": (
        2,
        {},
        lambda: {
            "before_stage2": lambda: None,
            "before_stage2_for_rows": lambda rows: None,
        },
        {},
    ),
    "no runner for the bucket": (200, {}, lambda: {"shared_partial": _shared(200)}, {}),
    "exact-M runner, padded call": (
        40,
        {},
        lambda: {"shared_partial": _shared(10)},
        {"bucket": 64, "direct": True},
    ),
    "exact-M runner": (
        64,
        {},
        lambda: {"shared_partial": _shared(16)},
        {"bucket": 64, "direct": True},
    ),
    "ragged": (
        30,
        {},
        lambda: {"shared_partial": _shared(20), "reduce_scatter_sizes": (7, 20, 2, 1)},
        {"bucket": 128, "ragged": True},
    ),
    "ragged on a runner without it": (
        30,
        {},
        lambda: {"shared_partial": _shared(20), "reduce_scatter_sizes": (7, 20, 2, 1)},
        {},
    ),
    "ragged, sizes do not add up": (
        30,
        {},
        lambda: {"shared_partial": _shared(20), "reduce_scatter_sizes": (7, 20, 2, 2)},
        {"bucket": 128, "ragged": True},
    ),
    "ragged, wrong rank count": (
        80,
        {},
        lambda: {"shared_partial": _shared(40), "reduce_scatter_sizes": (40, 40)},
        {"bucket": 128, "ragged": True},
    ),
    "ragged, above capacity": (
        40,
        {},
        lambda: {"shared_partial": _shared(33), "reduce_scatter_sizes": (1, 33, 3, 3)},
        {"bucket": 128, "ragged": True},
    ),
}


@pytest.mark.parametrize("name", sorted(_CASES))
def test_v2_runs_the_runtime_contract_as_legacy(monkeypatch, name):
    rows, extra, run_kw, runner_kw = _CASES[name]
    legacy_log, v2_log = [], []
    _JOINS.clear()
    seen, legacy_out = _legacy(
        monkeypatch,
        _runners(legacy_log, **runner_kw),
        _moe_args(rows, **extra),
        **run_kw(),
    )
    legacy_joins = len(_JOINS)
    _JOINS.clear()
    padded, v2_out = _v2(
        _runners(v2_log, **runner_kw), _moe_args(rows, **extra), **run_kw()
    )
    if isinstance(legacy_out, Exception):
        assert type(v2_out) is type(legacy_out), v2_out
        assert str(v2_out) == str(legacy_out)
        return
    assert not isinstance(v2_out, Exception), v2_out
    assert legacy_log == v2_log and legacy_joins == len(_JOINS)
    assert set(seen) == set(padded)
    for key, value in seen.items():
        other = padded[key]
        if isinstance(value, torch.Tensor):
            assert torch.equal(value, other), key
        else:
            assert value == other, key
    assert torch.equal(legacy_out, v2_out)


def test_direct_runner_refuses_output(monkeypatch):
    out = torch.empty(64, MODEL_DIM, dtype=torch.bfloat16)
    runner_kw = {"bucket": 64, "direct": True}
    _, legacy_err = _legacy(
        monkeypatch,
        _runners([], **runner_kw),
        _moe_args(64, output=out),
        shared_partial=_shared(16),
    )
    _, v2_err = _v2(
        _runners([], **runner_kw), _moe_args(64, output=out), shared_partial=_shared(16)
    )
    assert isinstance(legacy_err, RuntimeError) and str(legacy_err) == str(v2_err)


def test_reuse_synchronized_skips_the_barrier(monkeypatch):
    runner_kw = {"bucket": 64, "direct": True}
    legacy_log, v2_log = [], []
    kw = {"shared_partial": _shared(16), "reuse_is_synchronized": True}
    _legacy(monkeypatch, _runners(legacy_log, **runner_kw), _moe_args(64), **kw)
    _v2(_runners(v2_log, **runner_kw), _moe_args(64), **kw)
    assert legacy_log == v2_log and ("reuse_wait",) not in v2_log


def test_supports_and_bucket_match_the_runtime():
    runners = _runners([])
    runtime = CommFusedMoeRuntime(runners=runners)
    for tokens in (1, 2, 3, 4, 5, 32, 63, 64, 65, 100, 128, 129, 40000, 200000):
        configs = runners.configs
        assert stage2_rs.bucket_for(configs, tokens) == runtime.bucket_for(tokens)
        assert stage2_rs.supports(configs, tokens) == runtime.supports(tokens)


# The path and the legacy hook.


def _runtime_call(runtime, moe_args, **run_kw):
    call = {name: None for name in comm_fused.RUN_ARGS}
    call.update(reuse_is_synchronized=False, routes_may_be_missing=False)
    call.update(run_kw, runtime=runtime, moe_args=moe_args)
    return call


_CELLS = {"kernelName1": "the comm_fused row's"}


def _comm_rows_match(monkeypatch, cells=_CELLS):
    """v2's comm_fused row at each claimed bucket: `cells` (None: no row with the
    runtime's runner); the `(bucket, padded rows)` asked about."""
    asked = []

    def runtime_cells(runners, bucket, op):
        asked.append((bucket, op["topk_ids"].shape[0]))
        return cells

    monkeypatch.setattr(comm_fused, "_runtime_cells", runtime_cells)
    return asked


def test_claims_test_the_a8w4_claim_at_the_padded_count(monkeypatch):
    seen = []

    def a8w4_claims(op):
        seen.append(tuple(op["topk_ids"].shape))
        return True

    monkeypatch.setattr(comm_fused.a8w4, "claims", a8w4_claims)
    asked = _comm_rows_match(monkeypatch)
    runtime = CommFusedMoeRuntime(runners=_runners([]))
    assert comm_fused.claims(_runtime_call(runtime, _moe_args(3)))
    assert seen == [(4, TOPK)]
    ragged = _runtime_call(runtime, _moe_args(30), reduce_scatter_sizes=(7, 20, 2, 1))
    assert comm_fused.claims(ragged) and seen[-1] == (128, TOPK)
    # The runtime raises for these before its dispatch: legacy raises it.
    bad = _runtime_call(runtime, _moe_args(30), reduce_scatter_sizes=(1, 2))
    assert not comm_fused.claims(bad)
    # Arguments `fused_moe` does not take (the private `_fused_moe_impl` ones).
    private = _runtime_call(runtime, _moe_args(4, _q_dtype_a=torch.float8_e4m3fn))
    assert not comm_fused.claims(private)
    # A `fused_moe` argument `_fused_moe_impl` raises TypeError for.
    assert not comm_fused.claims(
        _runtime_call(runtime, _moe_args(4, clamp_shared=True))
    )
    # Both read block_size_M 0 and -1 as unset, and both take splitk.
    for extra in ({"block_size_M": 0}, {"block_size_M": -1}, {"splitk": 2}):
        assert comm_fused.claims(_runtime_call(runtime, _moe_args(4, **extra)))
    assert len(seen) == 5
    assert asked == []  # `run` looks the row up


def test_claims_need_no_comm_fused_row(monkeypatch):
    monkeypatch.setattr(comm_fused.a8w4, "claims", lambda op: True)
    asked = _comm_rows_match(monkeypatch, cells=None)
    runtime = CommFusedMoeRuntime(runners=_runners([]))
    assert comm_fused.claims(_runtime_call(runtime, _moe_args(3)))
    for path in (comm_fused.a8w4, *comm_fused.LOCAL_PATHS):
        monkeypatch.setattr(path, "claims", lambda op: False)
    assert not comm_fused.claims(_runtime_call(runtime, _moe_args(3)))
    assert asked == []


def test_a_call_without_its_comm_fused_row_runs_its_own_plan(monkeypatch):
    # The runtime runs `_fused_moe_impl`'s plan of the padded call: its tuned row or
    # the default, as `a8w4.LOCAL` resolves it without a comm_fused row's cells.
    monkeypatch.setattr(comm_fused.a8w4, "claims", lambda op: True)
    fake = _FakeLocal()
    monkeypatch.setattr(comm_fused.a8w4, "LOCAL", fake)
    monkeypatch.setattr(comm_fused, "_ADOPTED", {})
    asked = _comm_rows_match(monkeypatch, cells=None)
    kw = {"shared_partial": _shared(4)}
    legacy_log, v2_log = [], []
    _, expected = _legacy(monkeypatch, _runners(legacy_log), _moe_args(3), **kw)
    with moev2_mode("comm_fused"):
        _, out = _legacy(monkeypatch, _runners(v2_log), _moe_args(3), **kw)
    assert torch.equal(out, expected) and legacy_log == v2_log
    assert asked == [(4, 4)]
    assert [(shape, cells) for shape, _, cells in fake.ran] == [((4, TOPK), None)]
    assert fake.resolved == [None]


def test_the_hook_raises_while_legacys_variables_are_set(monkeypatch):
    from aiter.moev2 import envs, paths

    reread = envs.reload

    monkeypatch.setattr(comm_fused.a8w4, "claims", lambda op: True)
    asked = _comm_rows_match(monkeypatch)
    monkeypatch.setattr(paths, "active", lambda: (comm_fused.PATH,))
    monkeypatch.delenv(envs.AITER_MOEV2_TUNED_TABLE, raising=False)
    monkeypatch.delenv(envs.AITER_MOEV2_TUNED_TABLE_MODE, raising=False)
    call = _runtime_call(CommFusedMoeRuntime(runners=_runners([])), _moe_args(3))
    try:
        monkeypatch.setenv("AITER_CONFIG_FMOE", "/t.csv")
        reread()
        with pytest.raises(ValueError, match="AITER_CONFIG_FMOE set: .*comm_fused"):
            paths.route_to_v2(call, "comm_fused")
        assert asked == []
        monkeypatch.setenv(envs.AITER_MOEV2_TUNED_TABLE, "/v2.csv")
        monkeypatch.setenv(envs.AITER_MOEV2_TUNED_TABLE_MODE, "override")
        reread()
        with pytest.raises(ValueError, match="are both set"):
            paths.route_to_v2(call, "comm_fused")
        monkeypatch.delenv("AITER_CONFIG_FMOE")
        # A stale converted table raises before the row is looked up, with or
        # without a user's table.
        stale = comm_fused.tuned_table.stale
        monkeypatch.setattr(
            comm_fused.tuned_table, "stale", lambda **_: ("tuned_fmoe.csv (changed)",)
        )
        for user in (True, False):
            if not user:
                monkeypatch.delenv(envs.AITER_MOEV2_TUNED_TABLE)
                monkeypatch.delenv(envs.AITER_MOEV2_TUNED_TABLE_MODE)
            reread()
            with pytest.raises(ValueError, match=r"fmoe.csv \(changed\); regenerate"):
                paths.route_to_v2(call, "comm_fused")
        assert asked == []
        monkeypatch.setattr(comm_fused.tuned_table, "stale", stale)
        reread()
        assert paths.route_to_v2(call, "comm_fused") is comm_fused.PATH
        assert asked == []
    finally:
        monkeypatch.undo()
        reread()


def test_a_runner_set_without_a_shape_runs_the_padded_call_s_own_plan(monkeypatch):
    # A runner set not built from the tuned table (no `shape`) has no comm_fused row.
    monkeypatch.setattr(comm_fused.a8w4, "claims", lambda op: True)
    monkeypatch.setattr(
        comm_fused, "_local_problem", lambda op: pytest.fail("not looked up")
    )
    fake = _FakeLocal()
    monkeypatch.setattr(comm_fused.a8w4, "LOCAL", fake)
    monkeypatch.setattr(comm_fused, "_ADOPTED", {})
    log = []
    runtime = CommFusedMoeRuntime(runners=_runners(log))
    assert not hasattr(runtime.runners, "shape")
    call = _runtime_call(runtime, _moe_args(3))
    assert comm_fused.claims(call)
    call["shared_partial"] = _shared(4)
    assert comm_fused.run(call).shape == (3, MODEL_DIM)
    assert [cells for *_, cells in fake.ran] == [None]
    assert [entry[0] for entry in log] == ["shared", "runner"]


def test_run_declines_a_call_its_own_plan_declines(monkeypatch):
    _comm_rows_match(monkeypatch, cells=None)
    monkeypatch.setattr(comm_fused.a8w4, "claims", lambda op: True)
    # Declined, or a whole-graph plan: legacy looks its row up again for the staged
    # call (logging it again) and raises.
    for fake in (_FakeLocal(resolves=False), _FakeLocal(full_impl=object())):
        monkeypatch.setattr(comm_fused.a8w4, "LOCAL", fake)
        log = []
        call = _runtime_call(CommFusedMoeRuntime(runners=_runners(log)), _moe_args(3))
        call["shared_partial"] = _shared(4)
        assert comm_fused.run(call) is comm_fused.paths.DECLINED
        assert not [entry for entry in log if entry[0] in ("runner", "reuse_wait")]
        assert fake.ran == []


def test_not_impl_args_are_the_signature_difference():
    import inspect

    fused_moe = inspect.signature(legacy_fused_moe.fused_moe).parameters
    impl = inspect.signature(legacy_fused_moe._fused_moe_impl).parameters
    assert comm_fused.NOT_IMPL_ARGS == set(fused_moe) - set(impl)


class _Call:
    def __init__(self, args):
        self.args = args

    def __getitem__(self, name):
        return self.args[name]


class _Run:
    """What `CommFusedStage2.launch` reads and writes of `executor.Run`."""

    def __init__(self, op):
        self.c = _Call(op)
        self.metadata = SimpleNamespace(stage2=_ordinary_stage2)
        self.held = []
        self.values = {}


class _FakeLocal:
    """`a8w4.LOCAL`: resolves unless told not to; `run` launches the replaced stage 2
    as the executor does."""

    def __init__(self, resolves=True, full_impl=None):
        self.resolves, self.full_impl = resolves, full_impl
        self.ran, self.resolved = [], []

    def peek_call(self, op, cells=None):
        self.resolved.append(cells)
        if not self.resolves:
            return None
        return SimpleNamespace(
            metadata=SimpleNamespace(full_impl=self.full_impl),
            plan=SimpleNamespace(segments=()),
        )

    def run(self, op, stage2=None, cells=None):
        self.ran.append((tuple(op["topk_ids"].shape), str(stage2), cells))
        run = _Run(op)
        return stage2.segment.launch(run, stage2.params, _STAGE2_ARGS, _STAGE2_KWARGS)


def test_the_hook_routes_claimed_calls_to_v2(monkeypatch):
    monkeypatch.setattr(comm_fused.a8w4, "claims", lambda op: True)
    fake = _FakeLocal()
    monkeypatch.setattr(comm_fused.a8w4, "LOCAL", fake)
    monkeypatch.setattr(comm_fused, "_ADOPTED", {})
    _comm_rows_match(monkeypatch)
    log = []
    runtime = CommFusedMoeRuntime(runners=_runners(log))

    def legacy_impl(**kwargs):
        raise AssertionError("legacy must not run a claimed call")

    monkeypatch.setattr(legacy_fused_moe, "_fused_moe_impl", legacy_impl)
    with moev2_mode("comm_fused"):
        out = runtime.run(shared_partial=_shared(4), **_moe_args(3))
        runtime.run(shared_partial=_shared(4), **_moe_args(4))
    assert out.shape == (3, MODEL_DIM)
    assert [shape for shape, *_ in fake.ran] == [(4, TOPK), (4, TOPK)]
    assert fake.ran[0][1].startswith("comm_fused.stage2_rs(runner=_Config(m=4,")
    assert [cells for *_, cells in fake.ran] == [_CELLS] * 2
    assert fake.resolved == [_CELLS] * 2
    assert [entry[0] for entry in log] == ["shared", "runner"] * 2
    assert len(comm_fused._ADOPTED) == 1  # one segment per runner set


def test_a_declined_call_runs_on_legacy_before_any_barrier(monkeypatch):
    monkeypatch.setattr(comm_fused.a8w4, "claims", lambda op: True)
    monkeypatch.setattr(comm_fused.a8w4, "LOCAL", _FakeLocal(resolves=False))
    _comm_rows_match(monkeypatch)
    runner_kw = {"bucket": 64, "direct": True}
    kw = {"shared_partial": _shared(16)}
    _, expected = _legacy(monkeypatch, _runners([], **runner_kw), _moe_args(64), **kw)
    log = []
    with moev2_mode("comm_fused"):
        _, out = _legacy(monkeypatch, _runners(log, **runner_kw), _moe_args(64), **kw)
    # One barrier, legacy's: v2 declined before its own.
    assert log.count(("reuse_wait",)) == 1 and torch.equal(out, expected)


def test_every_runner_runs_the_plan_of_any_local_path(monkeypatch):
    """The call's local path runs it whatever its format, with no comm_fused row, on
    every runner, as the runtime does: the Direct runner (a stage 2 destination)
    launches the call's own stage 2, the Mega and Window runners read its arguments as
    a8w4's."""
    claiming = comm_fused.LOCAL_PATHS[1]
    monkeypatch.setattr(comm_fused.a8w4, "claims", lambda op: False)
    for path in comm_fused.LOCAL_PATHS:
        monkeypatch.setattr(path, "claims", lambda op, path=path: path is claiming)
    monkeypatch.setattr(comm_fused, "_ADOPTED", {})
    asked = _comm_rows_match(monkeypatch)
    for runner_kw, rows, shared_rows in (
        ({"bucket": 64, "direct": True}, 64, 16),
        ({}, 4, 4),
        ({}, 3, 3),
    ):
        fake = _FakeLocal()
        monkeypatch.setattr(claiming, "LOCAL", fake)
        kw = {"shared_partial": _shared(shared_rows)}
        runtime = CommFusedMoeRuntime(runners=_runners([], **runner_kw))
        assert comm_fused.claims(_runtime_call(runtime, _moe_args(rows), **kw))
        legacy_log, v2_log = [], []
        _, expected = _legacy(
            monkeypatch, _runners(legacy_log, **runner_kw), _moe_args(rows), **kw
        )
        with moev2_mode("comm_fused"):
            _, out = _legacy(
                monkeypatch, _runners(v2_log, **runner_kw), _moe_args(rows), **kw
            )
        assert torch.equal(out, expected) and legacy_log == v2_log
        bucket = runtime.bucket_for(rows)
        assert [(s, cells) for s, _, cells in fake.ran] == [((bucket, TOPK), None)]
        assert fake.resolved == [None]
    assert asked == []
    monkeypatch.setattr(claiming, "claims", lambda op: False)
    assert not comm_fused.claims(_runtime_call(runtime, _moe_args(4), **kw))


class _Named(Segment):
    def __init__(self, name, covers):
        self.name, self.covers = name, covers


def _local_plan():
    return MoePlan(
        (
            SegmentChoice(_Named("sort", (Op.SORT, Op.SORT))),
            SegmentChoice(_Named("g1", (Op.QUANT_A1, Op.QUANT_INTER))),
            SegmentChoice(_Named("g2", (Op.GEMM2, Op.REDUCE))),
        ),
        "tuned",
    )


def test_with_stage2_replaces_the_stage_2_only():
    choice = SegmentChoice(_Named("comm", (Op.GEMM2, Op.REDUCE)), Params(runner="r"))
    plan = _local_plan()
    replaced = local.with_stage2(plan, choice)
    assert [str(c) for c in replaced.segments] == [
        "sort",
        "g1",
        "comm(runner=r, wraps=g2)",
    ]
    assert replaced.segments[2].params["wraps"] is plan.segments[2]
    with pytest.raises(ValueError, match="does not cover"):
        local.with_stage2(
            _local_plan(), SegmentChoice(_Named("x", (Op.GEMM2, Op.GEMM2)))
        )
    with pytest.raises(ValueError, match="plan has no stage 2"):
        local.with_stage2(MoePlan(_local_plan().segments[:2], "tuned"), choice)


def test_the_comm_fused_stage_2_takes_the_arguments_of_the_one_it_wraps():
    from aiter.moev2.problem import CallFacts
    from aiter.moev2.segments.opus import OpusGemm2
    from aiter.ops.opus import moe_stage2_a8w4

    segment = stage2_rs.CommFusedStage2.adopt(SimpleNamespace(configs={}))
    params = Params(runner="r", wraps=SegmentChoice(OpusGemm2()))
    run = SimpleNamespace(
        stage2_func=moe_stage2_a8w4.opus_a8w4_stage2_wrapper,
        facts=CallFacts(opus_stage2_fp8=False),
    )
    assert segment.stage2_args(run, params) == {"stage2_fp8_enabled": False}
    run.stage2_func = object()
    assert segment.stage2_args(run, params) == {}


@dataclasses.dataclass(frozen=True)
class _Geometry:
    tp: int
    model_dim: int
    inter_dim: int
    experts: int
    topk: int
    comm: str
    add_shared: bool


def test_segment_lifecycle(monkeypatch):
    from aiter.ops.flydsl import comm_fused_moe_host as host

    configs = {1: _Config(1, 1)}
    adopted = stage2_rs.CommFusedStage2.adopt(SimpleNamespace(configs=configs))
    assert adopted.workspace_bytes() == MemoryNeed()
    adopted.check_context(None)
    adopted.prepare(None)  # allocated by its creator

    monkeypatch.setattr(host, "runner_arena_bytes", lambda c: 4096 * len(c))
    monkeypatch.setattr(stage2_rs, "_RUNNERS", {})
    shape = _Geometry(
        tp=2, model_dim=8, inter_dim=4, experts=8, topk=2, comm="ar", add_shared=True
    )
    created = stage2_rs.CommFusedStage2(configs, shape=shape)
    assert created.workspace_bytes() == MemoryNeed(symmetric=4096)
    ctx = engine_mod.EngineContext(SimpleNamespace(cpu_group=1), 0, 2, None, None)
    made, gathered = [], []

    def gather(out, mine, group):
        gathered.append((mine, group))
        out[:] = [mine] * len(out)

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    monkeypatch.setattr(
        host,
        "_LazyRunners",
        lambda *args: made.append(args)
        or SimpleNamespace(configs=configs, tp_group=args[0]),
    )
    created.check_context(ctx)
    created.prepare(ctx)
    assert gathered == [(None, 1)]  # the ranks' plan file rows: none
    assert made == [(ctx.comm, shape, configs)]
    assert created.workspace_bytes() == MemoryNeed()
    created.check_context(ctx)
    created.prepare(ctx)
    again = stage2_rs.CommFusedStage2(dict(configs), shape=shape)
    again.prepare(ctx)  # a second engine on the group shares the set
    assert again.runners is created.runners and len(made) == 1
    other = engine_mod.EngineContext(SimpleNamespace(cpu_group=2), 0, 2, None, None)
    with pytest.raises(ValueError, match="another TP group"):
        created.check_context(other)
    torch_group = engine_mod.EngineContext(object(), 0, 2, None, None)
    with pytest.raises(ValueError, match="GroupCoordinator"):
        stage2_rs.CommFusedStage2(configs, shape=shape).check_context(torch_group)
    wrong_tp = engine_mod.EngineContext(SimpleNamespace(cpu_group=1), 0, 4, None, None)
    with pytest.raises(ValueError, match="TP2"):
        stage2_rs.CommFusedStage2(configs, shape=shape).check_context(wrong_tp)
    assert len(made) == 1


def test_an_aborted_set_is_not_built_again(monkeypatch):
    """The engine aborts the segment on every rank after a failed prepare, where the
    set was built and where it was not; a later engine's `check_context` then refuses
    that group and geometry on every rank instead of building on some of them."""
    from aiter.ops.flydsl import comm_fused_moe_host as host

    monkeypatch.setattr(stage2_rs, "_ABORTED", [])
    monkeypatch.setattr(stage2_rs, "_RUNNERS", {})
    configs = {1: _Config(1, 1)}
    shape = _Geometry(
        tp=2, model_dim=8, inter_dim=4, experts=8, topk=2, comm="rs", add_shared=False
    )
    ctx = engine_mod.EngineContext(SimpleNamespace(cpu_group=1), 0, 2, None, None)
    made, fail = [], []

    def create(tp_group, shape, configs):
        made.append(tp_group)
        if fail:
            raise RuntimeError("register_communicator failed")
        return SimpleNamespace(configs=configs, tp_group=tp_group)

    monkeypatch.setattr(host, "_LazyRunners", create)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda out, mine, group: out.__setitem__(slice(None), [mine] * len(out)),
    )
    built = stage2_rs.CommFusedStage2(configs, shape=shape)
    built.prepare(ctx)
    stage2_rs._RUNNERS.clear()  # a rank that has not built it
    not_built = stage2_rs.CommFusedStage2(configs, shape=shape)
    fail.append(True)
    with pytest.raises(RuntimeError, match="register_communicator"):
        not_built.prepare(ctx)
    fail.clear()
    stage2_rs.CommFusedStage2(configs, shape=shape).abort()  # never prepared
    assert stage2_rs._ABORTED == []
    built.abort()
    not_built.abort()
    assert built.runners is None
    for segment in (built, not_built, stage2_rs.CommFusedStage2(configs, shape=shape)):
        with pytest.raises(RuntimeError, match="restart the process"):
            segment.check_context(ctx)
    assert len(made) == 2
    other = engine_mod.EngineContext(SimpleNamespace(cpu_group=2), 0, 2, None, None)
    fresh = stage2_rs.CommFusedStage2(configs, shape=shape)
    fresh.check_context(other)
    fresh.prepare(other)
    assert len(made) == 3
    runners = SimpleNamespace(configs=configs)
    adopted = stage2_rs.CommFusedStage2.adopt(runners)
    adopted.abort()  # the runtime's set: neither dropped nor recorded
    assert adopted.runners is runners
    adopted.check_context(ctx)
    adopted.prepare(ctx)


# The engine template.

_STAGE2 = stage2_rs.CommFusedStage2


def _template(
    monkeypatch,
    configs,
    side_inputs=("shared_partial",),
    options=(),
    claimed=True,
    segment=None,
):
    """A template over stub runners (or `segment`) and a stub a8w4 dispatch;
    `claimed`: the a8w4 claim passes (else it is the real one, which these meta
    weights fail)."""
    from aiter import dtypes
    from aiter.moev2.dispatch import tuned_table

    resolved = []
    if claimed:
        monkeypatch.setattr(comm_fused.a8w4, "why_not", lambda op: None)

    class _Local:
        def resolve_call(self, op, cells=None):
            m = op["topk_ids"].shape[0]
            assert cells == {"row": m}
            resolved.append(m)
            return SimpleNamespace(metadata={"m": m}, plan=_local_plan())

    monkeypatch.setattr(comm_fused.a8w4, "LOCAL", _Local())
    if segment is None:
        segment = _STAGE2.adopt(_Runners(configs, []))
    monkeypatch.setattr(stage2_rs, "CommFusedStage2", lambda configs, **kw: segment)
    rows = {m: tuned_table.CommCells(Params(m=m), {"row": m}) for m in configs}
    monkeypatch.setattr(
        comm_fused.CommFusedTemplate, "_file_rows", lambda self, shape: rows
    )
    monkeypatch.setattr(stage2_rs, "runner_config", lambda p, s, m: configs[p["m"]])
    monkeypatch.setattr(
        "aiter.ops.flydsl.comm_fused_moe_host.comm_fused_shape", lambda **kw: None
    )
    weights = engine_mod.MoeWeights(
        torch.empty(16, 64, 128, dtype=dtypes.fp4x2, device="meta"),
        torch.empty(16, 256, 16, dtype=dtypes.fp4x2, device="meta"),
    )
    template = comm_fused.CommFusedTemplate(
        weights,
        topk=TOPK,
        options={"quant_type": QuantType.per_1x32, **dict(options)},
        side_inputs=frozenset(side_inputs),
        tp_size=TP,
    )
    return template, segment, resolved


def test_template_plans_name_each_runner_bucket(monkeypatch):
    configs = {1: _Config(1, 1), 2: _Config(2, 2), 32768: _Config(32768, 32768)}
    template, segment, resolved = _template(monkeypatch, configs)
    one = template.resolve(1, False)
    assert one.stateful == (segment,) and one.side_inputs == {"shared_partial"}
    assert one.description.startswith(
        "comm_fused M=1: sort | g1 | comm_fused.stage2_rs(runner=_Config(m=1,"
    )
    assert template.resolve(4, False).description == "not served (no comm_fused runner)"
    top = template.resolve(32768, False)
    assert top.description.startswith("16385-32768 tokens: comm_fused M=32768: ")
    assert top.description.endswith(
        "; 32769-131071 tokens: not served (no comm_fused runner)"
    )
    assert top.supports(32768) and not top.supports(32769)
    # The runner is picked from the rank's rows: every rank must pass StepInfo's.
    assert one.equal_tokens and top.equal_tokens
    assert one.output_lifetime == top.output_lifetime == "until_next_forward"
    assert resolved == [1, 2, 32768, 1, 32768]  # each row's cells, then the plans


def test_template_plans_split_the_top_tier_at_each_runner(monkeypatch):
    configs = {m: _Config(m, m) for m in (32768, 65536, 131072)}
    template, _, _ = _template(monkeypatch, configs)
    parts = template.resolve(32768, False).description.split("; ")
    assert [p.split(": ")[:2] for p in parts] == [
        ["16385-32768 tokens", "comm_fused M=32768"],
        ["32769-65536 tokens", "comm_fused M=65536"],
        ["65537-131071 tokens", "comm_fused M=131072"],
    ]
    top = template.resolve(131072, False).description
    assert top.startswith("131072 tokens: comm_fused M=131072: ")
    assert top.endswith("; 131073+ tokens: not served (no comm_fused runner)")


@pytest.mark.parametrize(
    "options, reason",
    [
        ({"deterministic": True}, "deterministic=True"),
        ({"quant_type_a": QuantType.per_Token}, "quant_type_a QuantType.per_Token"),
    ],
)
def test_template_refuses_calls_the_a8w4_path_does_not_claim(
    monkeypatch, options, reason
):
    template, _, resolved = _template(
        monkeypatch, {1: _Config(1, 1)}, options=options, claimed=False
    )
    with pytest.raises(NotImplementedError, match=f"does not claim .*: {reason}"):
        template.resolve(1, False)
    assert resolved == []  # refused before the a8w4 plan is resolved


def test_template_side_inputs_are_checked(monkeypatch):
    with pytest.raises(ValueError, match="not per-call inputs"):
        _template(monkeypatch, {1: _Config(1, 1)}, side_inputs=("stage2_stream",))


def test_engine_supports_reports_unserved_counts(monkeypatch):
    configs = {1: _Config(1, 1), 2: _Config(2, 2), 4: _Config(4, 4)}
    template, _, _ = _template(monkeypatch, configs)
    eng = engine_mod.MoeEngine.create(template, max_tokens=8)
    with pytest.raises(engine_mod.EngineStateError):
        eng.supports(1)
    eng.prepare()
    assert eng.memory() == MemoryNeed()  # an adopted runner set: nothing to allocate
    supported = [eng.supports(t) for t in (1, 2, 3, 4, 5, 8, 9)]
    assert supported == [True, True, True, True, False, False, False]
    assert "not served" in eng.explain()


def test_engine_refuses_a_raw_group_before_building(monkeypatch):
    """The runner set refuses a context in the engine's preflight, where a refusal on
    one rank raises on all of them, so no rank enters the collective build."""
    from aiter.ops.flydsl import comm_fused_moe_host as host

    made, sized = [], []
    monkeypatch.setattr(host, "_LazyRunners", lambda *args: made.append(args))
    monkeypatch.setattr(host, "runner_arena_bytes", lambda c: sized.append(c) or 0)
    configs = {1: _Config(1, 1)}
    shape = SimpleNamespace(
        tp=1, model_dim=8, inter_dim=4, experts=8, topk=2, comm="rs", add_shared=False
    )
    segment = stage2_rs.CommFusedStage2(configs, shape=shape)
    template, _, _ = _template(monkeypatch, configs, segment=segment)
    ctx = engine_mod.EngineContext(object(), 0, 1, None, None)
    parallel = SimpleNamespace(world_size=1, input_replication=1)
    eng = engine_mod.MoeEngine(template, ctx, parallel, 1, 0)
    with pytest.raises(ValueError, match="GroupCoordinator"):
        eng.prepare()
    assert made == sized == [] and segment.runners is None


def test_engine_refuses_unequal_counts_on_every_rank(monkeypatch):
    # With 1 and 3 rows, two ranks would pick the M=1 and M=4 runners, whose
    # peer-visible workspaces differ: both refuse, the 3-row rank too.
    template, _, _ = _template(monkeypatch, {1: _Config(1, 1), 4: _Config(4, 4)})
    ctx = engine_mod.EngineContext(None, 0, 1, None, None)
    parallel = SimpleNamespace(world_size=1, input_replication=1)
    eng = engine_mod.MoeEngine(template, ctx, parallel, 4, 0)
    eng.prepare()
    prepared = []
    monkeypatch.setattr(stage2_rs, "prepare_call", lambda *a, **kw: prepared.append(a))
    for rows in (1, 3):
        x, ids = torch.ones(rows, 256), torch.zeros(rows, TOPK, dtype=torch.int32)
        with pytest.raises(ValueError, match="ranks have 1 to 3 tokens"):
            eng.forward(
                x,
                ids,
                torch.ones(rows, TOPK),
                weights=template.weights,
                step=engine_mod.StepInfo(
                    max_tokens_across_ranks=3, min_tokens_across_ranks=1
                ),
                side_inputs={"shared_partial": None},
            )
    assert prepared == []


def test_ragged_calls_need_only_a_runner_bucket(monkeypatch):
    # A uniform 3-row call cannot map onto the 4-row runner's 2 output rows; ragged
    # sizes pick the runner and rows themselves.
    configs = {4: _Config(4, 2)}
    assert not stage2_rs.supports(configs, 3)
    assert stage2_rs.supports(configs, 3, ragged=True)
    assert not stage2_rs.supports(configs, 5, ragged=True)
    template, _, _ = _template(
        monkeypatch, configs, side_inputs=("shared_partial", "reduce_scatter_sizes")
    )
    # Ragged ranks also pass the same rows, sum(reduce_scatter_sizes).
    assert template.resolve(4, False).equal_tokens
    eng = engine_mod.MoeEngine.create(template, max_tokens=4)
    eng.prepare()
    assert eng.supports(3, side_inputs=("shared_partial", "reduce_scatter_sizes"))
    uniform, _, _ = _template(monkeypatch, configs)
    eng = engine_mod.MoeEngine.create(uniform, max_tokens=4)
    eng.prepare()
    assert not eng.supports(3)


def test_padded_and_tuned_runs_decline_before_the_reuse_wait(monkeypatch):
    waits = []
    monkeypatch.setattr(comm_fused.api, "op_call", lambda padded: {})
    monkeypatch.setattr(comm_fused.a8w4.LOCAL, "peek_call", lambda op, cells=None: None)
    monkeypatch.setattr(
        comm_fused.a8w4.LOCAL, "call_declines", lambda op, resolution: "no"
    )
    monkeypatch.setattr(stage2_rs, "wait_for_reuse", waits.append)
    assert comm_fused.run_padded(None, {}, "fused", {}) is comm_fused.paths.DECLINED
    assert comm_fused.run_tuned(None, {}, "fused", None) is comm_fused.paths.DECLINED
    assert waits == []


class _DirectRunner:
    """A Direct runner on one GPU (TP1): the call's own stage 2 into its partial, then
    the partial plus the shared one (`reduce_scatter_add` of a single rank)."""

    supports_ragged_m = False
    supports_external_reuse_sync = True
    requires_reuse_wait_before_stage2_write = True

    def __init__(self, m, model_dim, sort_block_m):
        shape = SimpleNamespace(tp_size=1, add_shared=True)
        self.config = _Config(m, m, requires_exact_m=True, shape=shape)
        self.sort_block_m, self.rank = sort_block_m, 0
        self.partial = torch.zeros(m, model_dim, dtype=torch.bfloat16, device="cuda")
        self.output = torch.empty_like(self.partial)
        self.waits = 0

    @property
    def stage2_destination(self):
        return self.partial

    def wait_for_stage2_destination_reuse(self):
        self.waits += 1

    def prepare_shared_partial(self, shared):
        return shared

    def __call__(
        self,
        *,
        stage2_args,
        stage2_kwargs,
        shared_partial,
        ordinary_stage2,
        before_shared_add=None,
        reuse_waited_before_stage2_write=False,
    ):
        if int(stage2_kwargs["block_m"]) != self.sort_block_m:
            raise RuntimeError("Stage2 sort block does not match direct collective")
        ordinary_stage2(
            *stage2_args[:6], self.partial, *stage2_args[7:], **stage2_kwargs
        )
        torch.add(self.partial, shared_partial, out=self.output)
        return self.output


@dataclasses.dataclass(frozen=True)
class _MegaConfig:
    """What `comm_fused_moe_host._bind_inter_layout` and `_stage2_args` read."""

    m: int
    output_rows: int
    sort_block_m: int
    shape: object
    tile_m: int = 32
    sorted_input: bool = False
    requires_exact_m: bool = False


class _MegaRunner:
    """A Megakernel or Window runner on one GPU (TP1, no stage 2 destination) up to
    its kernels: it binds the intermediate layout and reads the stage 2 arguments as
    they do (`_stage2_args`: an MXFP8 intermediate into MXFP4 w2), then returns the
    shared partial."""

    supports_ragged_m = False
    supports_external_reuse_sync = False
    requires_reuse_wait_before_stage2_write = False
    stage2_destination = None

    def __init__(self, m, model_dim, inter_dim, sort_block_m):
        shape = SimpleNamespace(
            tp_size=1, add_shared=True, model_dim=model_dim, inter_dim=inter_dim
        )
        self.config = _MegaConfig(m, m, sort_block_m, shape)
        self.rank, self.waits = 0, 0

    def prepare_shared_partial(self, shared):
        return shared

    def __call__(
        self, *, stage2_args, stage2_kwargs, shared_partial, ordinary_stage2, **kw
    ):
        from aiter.ops.flydsl import comm_fused_moe_host as host

        host._bind_inter_layout(self, ordinary_stage2)
        host._stage2_args(stage2_args, stage2_kwargs, self.config)
        return shared_partial.clone()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("kind", ["direct", "mega"])
@pytest.mark.parametrize("quant", [QuantType.No, QuantType.per_Token])
def test_every_runner_runs_other_formats_as_legacy(monkeypatch, quant, kind):
    """A Direct runner and a Megakernel or Window one (stubbed on one GPU around the
    real kernels) on bf16 and per-token fp8 calls: v2 runs the a16w16 or a8w8_ptok plan
    with the runner as its stage 2, launching what legacy launches, with legacy's
    output and log lines, or legacy's error. The Direct runner's CK stage 2 accumulates
    into its partial (a TP2 run on gfx950 put legacy's reduce-scattered result 0.0018
    and 0.0066 from the torch reference); the other runners read a bf16 intermediate's
    `a2_scale` (None: AttributeError) and a per-token one's as a8w4's."""
    from moe_dispatch.comm_fused_differential import _ordinary_stage2_launches
    from moe_dispatch.differential import (
        _check_output,
        captured_logs,
        compare_launches,
    )
    from moe_dispatch.gpu_differential import (
        _clear_dispatch_caches,
        _without_build_output,
    )

    from aiter import ActivationType, dtypes, get_torch_quant
    from aiter.ops.shuffle import shuffle_weight

    model_dim, inter_dim, experts, topk = 1024, 256, 16, 4
    tokens = 64 if quant == QuantType.No else 16  # 2-stage CK for both
    g = torch.Generator().manual_seed(7)
    w1 = (torch.randn(experts, 2 * inter_dim, model_dim, generator=g) * 0.03).bfloat16()
    w2 = (torch.randn(experts, model_dim, inter_dim, generator=g) * 0.06).bfloat16()
    scales = {}
    if quant == QuantType.per_Token:
        to_fp8 = get_torch_quant(QuantType.per_Token)
        for name, w in (("w1", w1), ("w2", w2)):
            q, s = to_fp8(w.view(-1, w.shape[-1]), quant_dtype=dtypes.fp8)
            scales[f"{name}_scale"] = s.view(*w.shape[:-1], 1).cuda()
            if name == "w1":
                w1 = q.view(w.shape)
            else:
                w2 = q.view(w.shape)
    weights = {}
    for name, w in (("w1", w1), ("w2", w2)):
        weights[name] = shuffle_weight(w.cuda(), layout=(16, 16))
        weights[name].is_shuffled = True
    moe_args = {
        "hidden_states": (torch.randn(tokens, model_dim, generator=g) * 0.2)
        .bfloat16()
        .cuda(),
        "topk_weight": torch.softmax(torch.randn(tokens, topk, generator=g), -1).cuda(),
        "topk_ids": torch.stack(
            [torch.randperm(experts, generator=g)[:topk] for _ in range(tokens)]
        )
        .int()
        .cuda(),
        "activation": ActivationType.Silu,
        "quant_type": quant,
        **weights,
        **scales,
    }
    shared = (torch.randn(tokens, model_dim, generator=g) * 0.1).bfloat16().cuda()
    probe = {}

    def capture(*, ordinary_stage2, stage2_args, stage2_kwargs):
        probe["block_m"] = int(stage2_kwargs["block_m"])
        ordinary_stage2(*stage2_args, **stage2_kwargs)  # loads its module
        return stage2_args[6]

    with moev2_mode("off"):
        legacy_fused_moe._fused_moe_impl(**moe_args, _stage2_override=capture)

    def run(mode):
        _clear_dispatch_caches()
        if kind == "direct":
            runner = _DirectRunner(tokens, model_dim, probe["block_m"])
        else:
            runner = _MegaRunner(tokens, model_dim, inter_dim, probe["block_m"])
        runners = _Runners({tokens: runner.config}, [])
        runners.instances[tokens] = runner
        bench = []
        monkeypatch.setattr(legacy_fused_moe, "kernel_bench_callable", bench)
        with moev2_mode(mode), captured_logs() as logs:
            try:
                out = (
                    CommFusedMoeRuntime(runners=runners)
                    .run(shared_partial=shared, **moe_args)
                    .clone()
                )
            except AttributeError as exc:
                out = f"{type(exc).__name__}: {exc}"
            torch.cuda.synchronize()
        return out, bench, logs, runner.waits

    ran = []
    run_padded = comm_fused.run_padded
    monkeypatch.setattr(
        comm_fused,
        "run_padded",
        lambda *a, **k: ran.append(a[-1]) or run_padded(*a, **k),
    )
    ref, legacy_bench, legacy_logs, legacy_waits = run("off")
    ref2, _, _, _ = run("off")
    out, v2_bench, v2_logs, v2_waits = run("comm_fused")
    owner = {QuantType.No: "a16w16", QuantType.per_Token: "a8w8_ptok"}[quant]
    assert ran == [getattr(comm_fused, owner).LOCAL]
    assert _without_build_output(v2_logs) == _without_build_output(legacy_logs)
    assert v2_waits == legacy_waits == int(kind == "direct")
    if quant == QuantType.No and kind == "mega":
        assert ref == ref2 == out
        assert out.startswith("AttributeError: 'NoneType' object has no attribute")
        return
    old, _ = _ordinary_stage2_launches(legacy_bench)
    new, fused = _ordinary_stage2_launches(v2_bench)
    assert fused is not None and [n for n, _ in new] == ["stage1", "stage2"]
    assert not compare_launches(old, new, moe_args, ref, out)
    _check_output(owner, ref, ref2, out)
