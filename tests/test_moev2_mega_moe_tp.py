# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Path `mega_moe_tp` against legacy `MegaMoeTP.forward`, on CPU.

A `MegaMoeTP` without its constructor stands in for an instance: its small engine is a
`MegaMoeTPEngine` without its constructor (legacy's input checks and `tail_ok`, a
schedule choice without the tuned table, a forward that records its arguments) and its
big-M kernel a stub that records its calls. The same calls run through legacy `forward`
and through the path: the same steps with the same arguments, the same result and the
same errors. Also: the hook's arguments, the template's plans per bucket, and engines
over a fake instance (warm-up, weights, the optional tail, health, reset, release). The
TP GPU differential is tests/moe_dispatch/mega_moe_tp_differential.py.
"""

import contextlib
import dataclasses
import types
from unittest import mock

import pytest
import torch

pytest.importorskip("flydsl")

from moe_dispatch.differential import moev2_mode

from aiter import ActivationType
from aiter.moev2 import engine as eng
from aiter.moev2 import paths
from aiter.moev2.migration import mega_moe_tp as path
from aiter.moev2.segments import mega_moe_tp as seg_mod
from aiter.moev2.segments.base import MemoryNeed
from aiter.moev2.segments.mega_moe_tp import MegaMoeTPBigM, MegaMoeTPSmall, bigm_need
from aiter.ops.flydsl import mega_moe_tp as legacy
from aiter.ops.flydsl.kernels.mega_moe_tp import mega_moe_tp as legacy_engine

H, INTER, E, K = 64, 128, 9, 3
TAIL = path.TAIL
TAIL_BF16 = (*TAIL, path.TAIL_BF16)


def _value(v):
    if isinstance(v, torch.Tensor):
        return ("T", v.dtype, tuple(v.shape), v.float().tolist())
    if isinstance(v, (tuple, list)):
        return tuple(_value(x) for x in v)
    return v


def _out(out):
    return None if out is None else ("out", out.dtype, tuple(out.shape))


def _weights(scale=0):
    return {
        "w1": torch.full((E * 2 * INTER * H // 2,), scale, dtype=torch.uint8),
        "w1_scale": torch.full((E * 2 * INTER * H // 32,), scale, dtype=torch.uint8),
        "w2": torch.full((E * H * INTER // 2,), scale, dtype=torch.uint8),
        "w2_scale": torch.full((E * H * INTER // 32,), scale, dtype=torch.uint8),
    }


class _Engine(legacy_engine.MegaMoeTPEngine):
    """The small engine without its constructor: legacy's checks, a stub launch."""

    def __init__(self, log, tp, mode, mmax, lb_min, a8, weights):
        self.log = log
        self.device = torch.device("cpu")
        self.H, self.I, self.E, self.K = H, INTER, E, K
        self.rank, self.tp, self.mode, self.ar = 0, tp, mode, mode == "ar"
        self.mmax, self.lb_min, self.a8 = mmax, lb_min, a8
        self.sh8, self.a16 = False, False
        self.check = False
        self.tn_local, self.tn_eps, self.tn_gemma = True, 1e-6, True
        self.swiglu_limit = 7.0
        self.err = 0
        self.ctrl = torch.zeros(8, dtype=torch.int32)
        self.routes = torch.zeros(3, H, dtype=torch.bfloat16)
        self.y = torch.empty(mmax, H, dtype=torch.bfloat16)
        self.proutes = torch.zeros(1, H, dtype=torch.bfloat16)
        self.xg = torch.empty(100, dtype=torch.uint8)
        self._bind_weights(
            weights["w1"], weights["w1_scale"], weights["w2"], weights["w2_scale"]
        )

    def config(self, m):
        tot = m * self.tp
        if self.a8 and tot > 256:
            raise ValueError(f'act_dtype="fp8": {tot} tokens are beyond the dynamic')
        if self.lb_min and tot >= self.lb_min:
            return legacy_engine.LaunchCfg(4, lb=True)
        return legacy_engine.LaunchCfg(1 if tot <= 32 else 2, ll=True)

    def forward(self, x_local, topk_weights, topk_ids, out=None, tail=None, bf16=False):
        m = self._local_tokens(x_local, topk_weights, topk_ids)
        rows = m * self.tp if self.ar else m
        self._check_out(out, rows)
        self.log.append(
            ("small", _value(x_local), _value(topk_weights), _value(topk_ids))
            + (_out(out), _value(tail), bf16)
        )
        if m == 0:
            return x_local.new_empty((0, self.H)) if out is None else out
        if tail is not None and not self.tail_ok(m):
            raise ValueError(
                "tail: ag_rs, the LB schedule, at most TN_MAX local tokens"
            )
        y = torch.full((rows, self.H), float(len(self.log)), dtype=torch.bfloat16)
        if out is not None:
            y = out.copy_(y)
        if tail is not None:
            q, s = torch.ones(m * self.tp, self.H), torch.ones(m * self.tp)
            return (y, q, s, q * 2) if bf16 else (y, q, s)
        return y

    __call__ = forward

    def set_weights(self, w1, w1_scale, w2, w2_scale, shared=None):
        self.log.append(("set_weights", w1.data_ptr()))
        super().set_weights(w1, w1_scale, w2, w2_scale, shared)

    def prepare(self, local_tokens, tail=False, tail_bf16=False, warmup=True):
        self.log.append(("prepare", tuple(local_tokens), tail, tail_bf16, warmup))

    def poll_errors(self):
        return self.err

    def reset(self):
        self.log.append(("reset",))


class _BigM:
    """The big-M kernel's host object: records its calls."""

    device = torch.device("cpu")

    def __init__(self, log, tp):
        self.log, self.tp, self.err = log, tp, 0

    def moe(
        self,
        x,
        topk_weights,
        topk_ids,
        out=None,
        tail=None,
        local=False,
        gather=False,
        full=None,
    ):
        self.log.append(
            ("bigm", _value(x), _value(topk_weights), _value(topk_ids))
            + (_out(out), _value(tail), local, gather, _value(full))
        )
        rows = x.shape[0] * (self.tp if gather else 1)
        y = torch.full((rows, x.shape[1]), float(len(self.log)), dtype=torch.bfloat16)
        if out is not None:
            y = out.copy_(y)
        if tail is not None:
            return y, torch.ones(rows * self.tp, x.shape[1]), torch.ones(rows * self.tp)
        return y

    def gather_rows(self, rows, local=False):
        self.log.append(("gather_rows", _value(rows), local))
        return rows

    def set_weights(self, w1, w1_scale, w2, w2_scale, shared=None):
        self.log.append(("bigm.set_weights", w1.data_ptr()))

    def poll_errors(self):
        return self.err

    def reset(self):
        self.log.append(("bigm.reset",))

    def close(self):
        self.log.append(("bigm.close",))

    def io_rows_per_kernel(self, lo, hi):
        return [lo]

    def tailq(self, tail, local, gather):
        return ("tailq", tail, local, gather)

    def prepare_chunks(self, local_tokens):
        self.log.append(("prepare_chunks", tuple(local_tokens)))

    def precompile(self, rows, tailq, xl=False):
        self.log.append(("precompile", tuple(rows), tailq))


class _Fake(legacy.MegaMoeTP):
    """An instance without the constructor (see the module docstring)."""

    def __init__(
        self,
        mode="ag_rs",
        tp=4,
        max_local=64,
        small_max=32,
        bigm_m=33,
        lb_min=64,
        a8=False,
        rank=0,
        weights=None,
    ):
        weights = weights or _weights()
        self.cfg = legacy.MegaMoeTPConfig(
            rank=rank,
            world_size=tp,
            model_dim=H,
            inter_dim=INTER,
            experts=E,
            topk=K,
            max_local_tokens=max_local,
            activation=ActivationType.Swiglu,
            comm_mode=mode,
        )
        self.log = []
        self.engine = _Engine(self.log, tp, mode, small_max, lb_min, a8, weights)
        self.engine.arena = types.SimpleNamespace(
            close=lambda: self.log.append("close"),
            storage=torch.zeros(4096, dtype=torch.uint8),
        )
        self.engine16, self.a16_local, self.shared = None, 0, None
        self._pads = {}
        self.bigm_m = bigm_m
        self._bigm_max_local_tokens = max_local
        self._bigm = None
        self._stub = _BigM(self.log, tp)
        self._bigm_args = {**weights, "group": None, "device": None}

    def bigm(self):
        if self._bigm is None:
            self.log.append(("bigm()",))
            self._bigm = self._stub
        return self._bigm


def _inputs(rows, seed=0, wdtype=torch.float32, idtype=torch.int32):
    g = torch.Generator().manual_seed(rows + seed)
    x = torch.randn(rows, H, generator=g).to(torch.bfloat16)
    wts = torch.rand(rows, K, generator=g).to(wdtype)
    ids = torch.randint(0, E, (rows, K), generator=g).to(idtype)
    return x, wts, ids


def _tail(m, seed=1):
    g = torch.Generator().manual_seed(seed)
    res = torch.randn(m, H, generator=g).to(torch.bfloat16)
    return res, res.clone(), torch.randn(H, generator=g).to(torch.bfloat16)


@pytest.fixture(autouse=True)
def _on_gfx950(monkeypatch):
    """The device the templates resolve for (`claims`' device)."""
    monkeypatch.setattr(path, "get_gfx_runtime", lambda: "gfx950")


def _kcopy():
    return mock.patch.object(legacy, "_kcopy", lambda dst, src: dst.copy_(src))


def _both(build, call):
    """`(result or error, log)` of `call(instance)` on legacy and with the path."""
    got = []
    for mode in ("off", "mega_moe_tp"):
        mtp = build()
        with moev2_mode(mode), _kcopy():
            try:
                result = _value(call(mtp))
            except Exception as exc:  # noqa: BLE001
                result = f"{type(exc).__name__}: {exc}"
        got.append((result, mtp.log))
    return got


# name: (instance, rows, forward kwargs: out, tail, bf16, input dtypes)
CASES = {
    "small": ({}, 5, {}),
    "small, zero tokens": ({}, 0, {}),
    "small, out": ({}, 5, {"out": True}),
    "small, int64 ids and bf16 weights": (
        {},
        6,
        {"wdtype": torch.bfloat16, "idtype": torch.int64},
    ),
    "small, tail": ({}, 16, {"tail": True}),
    "small, tail bf16": ({}, 16, {"tail": True, "bf16": True}),
    "small, tail, out": ({}, 16, {"tail": True, "out": True}),
    "small, tail where it does not fuse": ({}, 5, {"tail": True}),
    "small, fp32 x": ({}, 5, {"x32": True}),
    "big": ({}, 40, {}),
    "big, out": ({}, 40, {"out": True}),
    "big, int64 ids and bf16 weights": (
        {},
        40,
        {"wdtype": torch.bfloat16, "idtype": torch.int64},
    ),
    "big, tail": ({}, 40, {"tail": True}),
    "big, tail bf16": ({}, 40, {"tail": True, "bf16": True}),
    "big, fp32 x": ({}, 40, {"x32": True}),
    "big, too many tokens": ({}, 65, {}),
    "small without big-M, too many tokens": ({"bigm_m": 0}, 40, {}),
    "ar small": ({"mode": "ar"}, 8, {}),
    "ar small, out": ({"mode": "ar"}, 8, {"out": True}),
    "ar small, not a multiple of tp": ({"mode": "ar"}, 6, {}),
    "ar small, not a multiple of tp, out": ({"mode": "ar"}, 6, {"out": True}),
    "ar small, tail": ({"mode": "ar"}, 128, {"tail": True}),
    "ar big": ({"mode": "ar"}, 160, {}),
    "ar big, out": ({"mode": "ar"}, 160, {"out": True}),
    "ar big, uneven": ({"mode": "ar"}, 158, {}),
    "ar big, uneven, out": ({"mode": "ar"}, 158, {"out": True}),
    "ar big, tail": ({"mode": "ar"}, 160, {"tail": True}),
}


def _call(rows, opts, ar):
    x, wts, ids = _inputs(rows, wdtype=opts.get("wdtype", torch.float32))
    ids = ids.to(opts.get("idtype", torch.int32))
    if opts.get("x32"):
        x = x.float()
    kwargs = {}
    if opts.get("tail"):
        local = -(-rows // 4) if ar else rows
        kwargs["tail"] = _tail(local)
        kwargs["bf16"] = opts.get("bf16", False)

    def call(mtp):
        if opts.get("out"):
            kwargs["out"] = torch.zeros(rows, H, dtype=torch.bfloat16)
        return mtp.forward(x, wts, ids, **kwargs)

    return call


@pytest.mark.parametrize("name", list(CASES))
def test_forward_matches_legacy(name):
    ctor, rows, opts = CASES[name]
    (ref, ref_log), (out, v2_log) = _both(
        lambda: _Fake(**ctor), _call(rows, opts, ctor.get("mode") == "ar")
    )
    assert out == ref
    assert v2_log == ref_log
    big = name.startswith(("big", "ar big"))
    if not isinstance(ref, str):
        assert ref_log[-1][0] in (("bigm", "gather_rows") if big else ("small",))


def test_off_gfx950_stays_legacy():
    x, wts, ids = _inputs(3)
    mtp = _Fake()
    runs = []
    with (
        moev2_mode("mega_moe_tp"),
        mock.patch.object(path, "get_gfx_runtime", return_value="gfx942"),
        mock.patch.object(path, "run", side_effect=runs.append),
    ):
        mtp.forward(x, wts, ids)
    assert runs == [] and mtp.log[-1][0] == "small"


def test_template_refuses_a_device_off_gfx950(monkeypatch):
    monkeypatch.setattr(path, "get_gfx_runtime", lambda: "gfx942")
    with pytest.raises(NotImplementedError, match="gfx950; this device is gfx942"):
        path.MegaMoeTPTemplate(_Fake()).resolve(1, False)


def test_hook_passes_every_argument():
    x, wts, ids = _inputs(3)
    out = torch.zeros(3, H, dtype=torch.bfloat16)
    tail = _tail(3)
    seen = []
    fake_path = types.SimpleNamespace(run=lambda call: seen.append(call) or "out")
    mtp = _Fake()
    with (
        moev2_mode("mega_moe_tp"),
        mock.patch.object(
            paths, "route_to_v2", side_effect=lambda call, entry: (entry, fake_path)[1]
        ) as route,
    ):
        assert mtp.forward(x, wts, ids, out=out, tail=tail, bf16=True) == "out"
        assert mtp(x, wts, ids) == "out"
    assert [c.args[1] for c in route.call_args_list] == ["mega_tp", "mega_tp"]
    common = {"mtp": mtp, "x": x, "topk_weights": wts, "topk_ids": ids}
    assert seen[0] == {**common, "out": out, "tail": tail, "bf16": True}
    assert seen[1] == {**common, "out": None, "tail": None, "bf16": False}
    assert mtp.log == []


def test_declined_runs_legacy():
    x, wts, ids = _inputs(3)
    mtp = _Fake()
    declined = types.SimpleNamespace(run=lambda call: paths.DECLINED)
    with (
        moev2_mode("mega_moe_tp"),
        mock.patch.object(paths, "route_to_v2", return_value=declined),
    ):
        mtp.forward(x, wts, ids)
    assert [s[0] for s in mtp.log] == ["small"]


# The template.


def test_template_plans_split_at_the_switch():
    template = path.MegaMoeTPTemplate(_Fake(bigm_m=40))
    small = template.resolve(32, False)
    default = "  [] (source=default)"
    assert small.description == (
        "mega_moe_tp.small(capacity=32, comm_dtype=bf16, comm_mode=ag_rs)" + default
    )
    assert small.stateful == (template.small,) and small.graph_capturable
    assert small.output_lifetime == "until_next_forward" and small.zero_tokens_ok
    mixed = template.resolve(64, False)
    assert mixed.description == (
        "33-39 tokens: mega_moe_tp.small(capacity=32, comm_dtype=bf16, comm_mode=ag_rs)"
        f"{default}; 40-64 tokens: mega_moe_tp.bigm(capacity=64, comm_dtype=bf16, "
        f"comm_mode=ag_rs, threshold=40){default}"
    )
    assert mixed.stateful == (template.small, template.bigm)
    assert not mixed.graph_capturable
    # Small or big-M is picked from the rank's count: every rank must pass StepInfo's.
    assert small.equal_tokens and mixed.equal_tokens
    with pytest.raises(NotImplementedError, match="above the instance's 64"):
        template.resolve(128, False)
    assert small.identity != template.resolve(16, False).identity
    assert path.MegaMoeTPTemplate(_Fake(bigm_m=40)).resolve(32, False).identity == (
        small.identity
    )
    other = path.MegaMoeTPTemplate(_Fake(bigm_m=40, lb_min=256))
    assert other.resolve(32, False).identity != small.identity
    every_row = _Fake(bigm_m=40)
    every_row.engine.tn_local = False
    every_row_plan = path.MegaMoeTPTemplate(every_row).resolve(32, False)
    assert every_row_plan.identity != small.identity
    rank3 = path.MegaMoeTPTemplate(_Fake(bigm_m=40, rank=3))
    for bucket in (32, 64):
        assert rank3.resolve(bucket, False).identity == (
            template.resolve(bucket, False).identity
        ), "every rank resolves the same plan"
    assert template.resolve(1, False).optional_side_inputs == frozenset()
    tailed = path.MegaMoeTPTemplate(_Fake(), tail=True).resolve(1, False)
    assert tailed.optional_side_inputs == frozenset(TAIL)
    bf16 = path.MegaMoeTPTemplate(_Fake(), tail_bf16=True).resolve(1, False)
    assert bf16.optional_side_inputs == frozenset(TAIL_BF16)
    assert bf16.identity != tailed.identity


def test_template_plans_without_big_m():
    template = path.MegaMoeTPTemplate(_Fake(bigm_m=0, small_max=64))
    plan = template.resolve(64, False)
    assert plan.description.startswith("mega_moe_tp.small(capacity=64")
    assert plan.graph_capturable
    with pytest.raises(NotImplementedError, match="above the instance's 64"):
        template.resolve(128, False)


def test_template_refuses_a_shared_expert():
    mtp = _Fake()
    mtp.shared = (torch.zeros(1, dtype=torch.uint8),) * 4
    with pytest.raises(NotImplementedError, match="shared expert"):
        path.MegaMoeTPTemplate(mtp)


def test_template_plans_in_the_ar_mode():
    template = path.MegaMoeTPTemplate(_Fake(mode="ar", bigm_m=40))
    plan = template.resolve(256, False)
    assert plan.description.startswith("129-156 tokens: mega_moe_tp.small")
    assert "; 157-256 tokens: mega_moe_tp.bigm" in plan.description
    assert template._small_locals(129, 156) == list(range(33, 40))


@pytest.mark.parametrize(
    "ctor, supported, unsupported",
    [
        ({}, [0, 1, 32, 33, 64], [65]),
        ({"mode": "ar"}, [0, 4, 6, 126, 128, 129, 130, 158, 256], [257]),
        ({"a8": True, "bigm_m": 0, "small_max": 64}, [1, 64], [65]),
        ({"a8": True, "bigm_m": 0, "small_max": 128, "max_local": 128}, [64], [65]),
        # An explicit bigm_min_tokens above the capacity: legacy runs neither on 33-47.
        ({"small_max": 32, "bigm_m": 48}, [32, 48, 64], [33, 47]),
    ],
)
def test_template_supports_what_legacy_takes(ctor, supported, unsupported):
    template = path.MegaMoeTPTemplate(_Fake(**ctor))
    for rows in supported + unsupported:
        try:
            plan = template.resolve(eng.bucket_of(rows), False)
        except NotImplementedError:
            assert rows in unsupported, rows
            continue
        assert plan.supports(rows) == (rows in supported), rows


@pytest.mark.parametrize(
    "ctor, rows, fused",
    [
        ({}, 15, False),  # 60 global tokens: the dynamic schedule
        ({}, 16, True),
        ({}, 32, True),
        ({}, 40, True),  # big-M, ag_rs
        ({"mode": "ar"}, 128, False),
        ({"mode": "ar"}, 160, False),
    ],
)
def test_template_tail_is_legacy_tail_ok(ctor, rows, fused):
    mtp = _Fake(**ctor)
    assert fused == mtp.tail_ok(mtp._local(rows))
    for kw, plain, bf16 in (
        ({"tail": True}, fused, False),
        ({"tail_bf16": True}, False, fused),
        ({"tail": True, "tail_bf16": True}, fused, fused),
    ):
        template = path.MegaMoeTPTemplate(mtp, **kw)
        assert template._supports_tail(rows, TAIL) == plain, kw
        assert template._supports_tail(rows, TAIL_BF16) == bf16, kw
        assert not template._supports_tail(rows, TAIL[:2])
        assert not template._supports_tail(rows, (*TAIL[:2], path.TAIL_BF16))


def test_template_digests():
    assert set(path.MegaMoeTPTemplate(_Fake()).digests()) == {
        "mega_moe_tp_tuned",
        "mega_moe_tp_bigm_tuned",
    }


# Engines over a fake instance (one rank).


def _engine(mtp, capture=32, **kw):
    template = path.MegaMoeTPTemplate(mtp, **kw)
    engine = eng.MoeEngine.create(template, max_tokens=64, capture_max_tokens=capture)
    engine.prepare()
    return engine


def _moe_weights(scale=0):
    w = _weights(scale)
    return eng.MoeWeights(w["w1"], w["w2"], w["w1_scale"], w["w2_scale"])


@pytest.mark.parametrize(
    "kw, flags",
    [
        ({}, (False, False)),
        ({"tail": True}, (True, False)),
        ({"tail_bf16": True}, (False, True)),
        ({"tail": True, "tail_bf16": True}, (True, True)),
    ],
)
def test_capture_prepares_the_instance_once(kw, flags):
    mtp = _Fake(tp=1, bigm_m=40, small_max=39)
    engine = _engine(mtp, **kw)
    assert mtp.log == []
    with mock.patch("torch.cuda.synchronize"):
        engine.capture()
    small = [s for s in mtp.log if s[0] == "prepare"]
    assert small == [("prepare", tuple(range(1, 33)), *flags, True)]
    # Big-M is reachable (max_local_tokens 64): legacy's prepare sets it up and warms it.
    names = [s[0] for s in mtp.log]
    assert names[:4] == ["prepare", "bigm()", "prepare_chunks", "precompile"]
    assert names[-1] == ("gather_rows" if flags[1] else "bigm")


def test_a_second_engine_prepares_its_new_counts():
    mtp = _Fake(tp=1, bigm_m=40, small_max=39)
    template = path.MegaMoeTPTemplate(mtp)

    def capture(n):
        engine = eng.MoeEngine.create(template, max_tokens=n, capture_max_tokens=n)
        engine.prepare()
        with mock.patch("torch.cuda.synchronize"):
            engine.capture()
        engine.release()
        return [s[1] for s in mtp.log if s[0] == "prepare"]

    assert capture(16) == [tuple(range(1, 17))]
    assert capture(16) == [tuple(range(1, 17))]
    assert capture(32) == [tuple(range(1, 17)), tuple(range(1, 33))]


def test_capture_prepares_only_the_counts_the_small_engine_runs():
    mtp = _Fake(tp=1, a8=True, bigm_m=0, small_max=512, max_local=512)
    engine = eng.MoeEngine.create(
        path.MegaMoeTPTemplate(mtp), max_tokens=512, capture_max_tokens=512
    )
    engine.prepare()
    with mock.patch("torch.cuda.synchronize"):
        engine.capture()
    assert [s for s in mtp.log if s[0] == "prepare"] == [
        ("prepare", tuple(range(1, 257)), False, False, True)
    ]


def test_a_captured_bucket_cannot_reach_big_m():
    with pytest.raises(NotImplementedError, match="not graph-capturable"):
        _engine(_Fake(tp=1), capture=64)


def test_engine_binds_the_layer_weights_and_runs_legacy():
    layer_a = _weights()
    mtp = _Fake(tp=1, weights=layer_a)
    engine = _engine(mtp, capture=0)
    x, wts, ids = _inputs(5)
    same = eng.MoeWeights(
        layer_a["w1"], layer_a["w2"], layer_a["w1_scale"], layer_a["w2_scale"]
    )
    engine.forward(x, ids, wts, weights=same)
    assert [s[0] for s in mtp.log] == ["small"]
    layer_b = _moe_weights(1)
    y = engine.forward(x, ids, wts, weights=layer_b)
    assert [s[0] for s in mtp.log[1:]] == ["set_weights", "small"]
    assert mtp.engine.w1.data_ptr() == layer_b.w1.data_ptr()
    assert y.shape == (5, H)
    engine.forward(x, ids, wts, weights=layer_b)
    assert [s[0] for s in mtp.log[3:]] == ["small"]
    x40, wts40, ids40 = _inputs(40)
    engine.forward(x40, ids40, wts40, weights=layer_b)
    assert [s[0] for s in mtp.log[4:]] == ["bigm()", "bigm"]
    engine.forward(x40, ids40, wts40, weights=_moe_weights(2))
    assert [s[0] for s in mtp.log[6:]] == ["set_weights", "bigm.set_weights", "bigm"]
    bad = eng.MoeWeights(
        torch.zeros(3, dtype=torch.uint8),
        layer_b.w2,
        layer_b.w1_scale,
        layer_b.w2_scale,
    )
    with pytest.raises(ValueError, match="weights.w1"):
        engine.forward(x, ids, wts, weights=bad)


def test_a_strided_alias_of_the_bound_weights_is_not_the_binding():
    mtp = _Fake(tp=1)
    engine = _engine(mtp, capture=0)
    x, wts, ids = _inputs(5)
    layer = _moe_weights(1)
    n = layer.w1.numel()
    base = torch.zeros(2 * n, dtype=layer.w1.dtype)
    engine.forward(
        x,
        ids,
        wts,
        weights=eng.MoeWeights(base[:n], layer.w2, layer.w1_scale, layer.w2_scale),
    )
    assert mtp.engine.w1.data_ptr() == base.data_ptr()
    alias = eng.MoeWeights(base[::2], layer.w2, layer.w1_scale, layer.w2_scale)
    assert alias.w1.shape == (n,) and alias.w1.data_ptr() == base.data_ptr()
    calls = len(mtp.log)
    with pytest.raises(ValueError, match="w1: need a contiguous tensor"):
        engine.forward(x, ids, wts, weights=alias)
    assert [s[0] for s in mtp.log[calls:]] == ["set_weights"]


def test_engine_serves_the_tail_where_legacy_fuses_it():
    mtp = _Fake(tp=1, lb_min=16)
    engine = _engine(mtp, capture=0, tail=True)
    w = _moe_weights()
    assert engine.supports(16, side_inputs=TAIL) and engine.supports(40, TAIL)
    assert not engine.supports(15, side_inputs=TAIL) and engine.supports(15)
    assert not engine.supports(16, side_inputs=TAIL[:2])
    x, wts, ids = _inputs(16)
    side = dict(zip(TAIL, _tail(16)))
    out = torch.zeros(16, H, dtype=torch.bfloat16)
    y, q, scale = engine.forward(x, ids, wts, weights=w, side_inputs=side, out=out)
    assert y is out and q.shape == (16, H) and scale.shape == (16,)
    assert mtp.log[-1][5] == _value(tuple(side[n] for n in TAIL))
    plain = engine.forward(x, ids, wts, weights=w)
    assert isinstance(plain, torch.Tensor)
    x15, wts15, ids15 = _inputs(15)
    calls = len(mtp.log)
    with pytest.raises(ValueError, match="does not serve 15 tokens with side inputs"):
        engine.forward(
            x15, ids15, wts15, weights=w, side_inputs=dict(zip(TAIL, _tail(15)))
        )
    assert len(mtp.log) == calls
    with pytest.raises(ValueError, match="with side inputs \\['res_in'\\]"):
        engine.forward(x, ids, wts, weights=w, side_inputs={"res_in": side["res_in"]})
    untailed = _engine(_Fake(tp=1, lb_min=16), capture=0)
    assert not untailed.supports(16, side_inputs=TAIL)
    with pytest.raises(ValueError, match="not read"):
        untailed.forward(x, ids, wts, weights=w, side_inputs=side)


def test_engine_picks_the_tail_kind_per_call():
    mtp = _Fake(tp=1, lb_min=16)
    engine = _engine(mtp, capture=0, tail=True, tail_bf16=True)
    assert engine.supports(16, TAIL) and engine.supports(16, TAIL_BF16)
    x, wts, ids = _inputs(16)
    side = dict(zip(TAIL, _tail(16)))
    w = _moe_weights()
    assert len(engine.forward(x, ids, wts, weights=w, side_inputs=side)) == 3
    assert mtp.log[-1][-1] is False
    bf16 = {**side, path.TAIL_BF16: True}
    assert len(engine.forward(x, ids, wts, weights=w, side_inputs=bf16)) == 4
    assert mtp.log[-1][-1] is True
    with pytest.raises(ValueError, match="does not serve 16 tokens with side inputs"):
        engine.forward(x, ids, wts, weights=w, side_inputs={path.TAIL_BF16: True})
    with pytest.raises(ValueError, match="pass True or omit it"):
        engine.forward(x, ids, wts, weights=w, side_inputs={**side, path.TAIL_BF16: 0})
    plain_only = _engine(_Fake(tp=1, lb_min=16), capture=0, tail=True)
    assert not plain_only.supports(16, TAIL_BF16)
    with pytest.raises(ValueError, match="not read"):
        plain_only.forward(x, ids, wts, weights=w, side_inputs=bf16)
    bf16_only = _engine(_Fake(tp=1, lb_min=16), capture=0, tail_bf16=True)
    assert bf16_only.supports(16, TAIL_BF16) and not bf16_only.supports(16, TAIL)


def test_engine_memory_is_the_instance_s():
    mtp = _Fake(tp=1)
    small = MegaMoeTPSmall.adopt(mtp).workspace_bytes()
    assert small.symmetric == 4096
    assert small.device == 8 * 4 + (3 + mtp.engine.mmax + 1) * H * 2 + 100
    need = bigm_need(mtp.cfg)
    assert need.device > 0 and need.symmetric % 256 == 0
    assert MegaMoeTPBigM.adopt(mtp).workspace_bytes() == need
    engine = _engine(mtp, capture=0)
    assert engine.memory() == small + need, "each segment once, over every bucket"
    no_big = _Fake(tp=1, bigm_m=0, small_max=64)
    assert MegaMoeTPBigM.adopt(no_big).workspace_bytes() == MemoryNeed()
    assert (
        _engine(no_big, capture=0).memory()
        == MegaMoeTPSmall.adopt(no_big).workspace_bytes()
    )
    below = _Fake(tp=1, max_local=128, small_max=64, bigm_m=65)
    eager = _engine(below, capture=0)
    assert eager.memory() == MegaMoeTPSmall.adopt(below).workspace_bytes()
    captured = _engine(_Fake(tp=1, max_local=128, small_max=64, bigm_m=65))
    assert captured.memory() == eager.memory() + bigm_need(
        below.cfg
    ), "capture() sets big-M up when the instance reaches it"
    budget = small.total + need.total - 1
    template = path.MegaMoeTPTemplate(_Fake(tp=1))
    over = eng.MoeEngine.create(template, max_tokens=64, memory_budget=budget)
    with pytest.raises(eng.MemoryBudgetExceeded, match="mega_moe_tp.bigm"):
        over.prepare()


def test_engine_health_reset_release():
    mtp = _Fake(tp=1)
    engine = _engine(mtp, capture=0)
    assert engine.health().ok
    engine.reset()
    assert mtp.log == [("reset",)]  # no big-M kernel yet
    x40, wts40, ids40 = _inputs(40)
    engine.forward(x40, ids40, wts40, weights=_moe_weights())
    engine.reset()
    assert mtp.log[-2:] == [("reset",), ("bigm.reset",)]
    mtp._stub.err = 1
    health = engine.health()
    assert not health.ok and "big-M wait on a peer gave up" in health.reasons[0]
    mtp._stub.err = 0
    other = _Fake(tp=1)
    engine2 = _engine(other, capture=0)
    other.engine.err = legacy_engine._ERR_NAMES[0][0] | legacy_engine._ERR_NAMES[3][0]
    health = engine2.health()
    assert not health.ok
    assert "a wait inside the kernel timed out (flag|reduce)" in health.reasons[0]
    assert engine2.state == eng.EngineState.FAILED
    third = _Fake(tp=1)
    engine3 = _engine(third, capture=0)
    engine3.release()
    assert "close" not in third.log and ("bigm.close",) not in third.log
    both = _Fake(tp=1)
    both._bigm = both._stub
    both._stub.err, both.engine.err = 1, legacy_engine._ERR_NAMES[0][0]
    reason = MegaMoeTPSmall.adopt(both).health()
    assert reason.index("big-M wait on a peer gave up") < reason.index("timed out")


def test_a_failed_capture_warmup_runs_again():
    mtp = _Fake(tp=1, bigm_m=40, small_max=39)
    template = path.MegaMoeTPTemplate(mtp)
    template.resolve(32, True)
    with (
        mock.patch.object(
            mtp.engine, "prepare", side_effect=[RuntimeError("watchdog"), None]
        ) as prepare,
        mock.patch("torch.cuda.synchronize"),
    ):
        with pytest.raises(RuntimeError, match="watchdog"):
            template._warmup()
        template._warmup()
        template._warmup()
    assert prepare.call_count == 2


def test_engine_rejects_an_instance_of_another_rank(monkeypatch):
    mtp = _Fake(tp=4, rank=1)
    mtp.engine.arena.group = "tp"
    monkeypatch.setattr(seg_mod, "_group_ranks", {"tp": [0, 1, 2, 3]}.get)
    segment = MegaMoeTPSmall.adopt(mtp)
    with pytest.raises(
        ValueError, match="rank 1 of 4; the engine's group has rank 0 of 4"
    ):
        segment.check_context(eng.EngineContext("tp", 0, 4, None, None))
    segment.check_context(eng.EngineContext("tp", 1, 4, None, None))


def test_engine_rejects_an_instance_of_another_group(monkeypatch):
    """Instances built on ranks [0, 1] and [2, 3] are each rank 1 or 0 of 2 in an
    engine over [0, 3], but wait on their own peers."""
    mtp = _Fake(tp=2, rank=1)
    mtp.engine.arena.group = "built"
    groups = {"built": [0, 1], "engine": [0, 3], "coordinator": [0, 1]}
    monkeypatch.setattr(seg_mod, "_group_ranks", groups.get)
    segment = MegaMoeTPSmall.adopt(mtp)
    with pytest.raises(
        ValueError,
        match=r"the instance's group is global ranks \[0, 1\], the engine's \[0, 3\]",
    ):
        segment.check_context(eng.EngineContext("engine", 1, 2, None, None))
    segment.check_context(eng.EngineContext(object(), 1, 2, None, None, "coordinator"))


def test_group_ranks_reads_a_coordinators_cpu_group(monkeypatch):
    import torch.distributed as dist

    monkeypatch.setattr(dist, "get_process_group_ranks", lambda g: ["ranks of", g])
    assert seg_mod._group_ranks(types.SimpleNamespace(cpu_group="cpu")) == [
        "ranks of",
        "cpu",
    ]
    assert seg_mod._group_ranks("pg") == ["ranks of", "pg"]
    assert seg_mod._group_ranks(None) == ["ranks of", dist.group.WORLD]


def test_segments_adopt_one_instance():
    mtp = _Fake()
    small, bigm = MegaMoeTPSmall.adopt(mtp), MegaMoeTPBigM.adopt(mtp)
    assert small.mtp is bigm.mtp is mtp
    assert not small.serves(32) and bigm.serves(33)
    small.release()
    small.abort()
    assert mtp.log == []


def test_path_registration():
    assert "mega_tp" in paths.ENTRIES
    registered = paths.registered()["mega_moe_tp"]
    assert registered is path.PATH and registered.entry == "mega_tp"
    assert not registered.graduated
    assert registered.dispatch_record is None and not registered.segments


def _patch_bigm_cpu(monkeypatch, *, world_size=4, rank=0, cu=256):
    """Patch legacy MegaMoeTP + SdmaComm so MegaMoeTP.bigm() runs on CPU."""
    from aiter.ops.flydsl.kernels.mega_moe_tp import bigm_compute as bc

    align = seg_mod._engine_module()._ALIGN

    class _FakeSdma:
        def __init__(self, *, group=None, num_queues=8, device=None):
            self.group, self.world, self.rank, self.nq = (
                group,
                world_size,
                rank,
                num_queues,
            )
            self.device, self._cursor, self._slices = torch.device("cpu"), 0, {}

        def reserve(self, name: str, nbytes: int) -> None:
            off = -(-self._cursor // align) * align
            n = max(int(nbytes), 1)
            self._slices[name] = types.SimpleNamespace(offset=off, nbytes=n)
            self._cursor = off + n

        def offset(self, name: str) -> int:
            return self._slices[name].offset

        def commit(self):
            self.storage = torch.empty(
                -(-self._cursor // align) * align, dtype=torch.uint8, device=self.device
            )
            self.base = int(self.storage.data_ptr())
            self.bases = torch.zeros(self.world, dtype=torch.int64, device=self.device)
            self.consumed = torch.zeros(
                (2, self.world * self.nq), dtype=torch.int32, device=self.device
            )
            self.dev_comm = types.SimpleNamespace(ptr=0)
            return self

        def view(self, name: str, shape, dtype: torch.dtype) -> torch.Tensor:
            sl = self._slices[name]
            n = torch.Size(shape).numel() * dtype.itemsize
            return self.storage[sl.offset : sl.offset + n].view(dtype).view(shape)

    def _fake_engine(**kw):
        mmax = kw["max_local_tokens"]
        tp, ar = kw["world_size"], kw["comm_mode"] == "ar"

        def _local_tokens(x, tw, ids, limit=0, uneven=False):
            m = -(-x.shape[0] // tp) if ar else x.shape[0]
            if m > (limit or mmax):
                raise ValueError(f"{m} > {limit or mmax}")
            return m

        return types.SimpleNamespace(
            mmax=mmax,
            arena=types.SimpleNamespace(close=lambda: None),
            tn_eps=1e-6,
            tn_gemma=True,
            tn_local=True,
            swiglu_limit=7.0,
            prepare=lambda *a: None,
            _local_tokens=_local_tokens,
            _check_out=lambda *a, **kw: None,
            _check_tail=lambda *a, **kw: None,
        )

    monkeypatch.setattr(legacy, "mega_moe_tp_supported", lambda: True)
    monkeypatch.setattr(
        legacy, "device_key", lambda d=None: {"gfx": "gfx950", "cu_num": cu}
    )
    monkeypatch.setattr(
        bc, "device_key", lambda d=None: {"gfx": "gfx950", "cu_num": cu}
    )
    monkeypatch.setattr(legacy, "MegaMoeTPEngine", _fake_engine)
    monkeypatch.setattr(bc, "SdmaComm", _FakeSdma)
    monkeypatch.setattr(bc.dist, "get_world_size", lambda g=None: world_size)
    monkeypatch.setattr(bc.dist, "get_rank", lambda g=None: rank)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda d=None: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda d=None: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda d=None: types.SimpleNamespace(multi_processor_count=cu),
    )


def _owned_device_bytes(bigm) -> int:
    skip = {bigm.sd.storage.untyped_storage().data_ptr()}
    for t in bigm.w + (bigm.wsh or ()):
        skip.add(t.untyped_storage().data_ptr())
    seen, total = set(), 0

    def walk(obj):
        nonlocal total
        if isinstance(obj, torch.Tensor):
            ptr = obj.untyped_storage().data_ptr()
            if ptr not in skip and ptr not in seen:
                seen.add(ptr)
                total += obj.nbytes
        elif isinstance(obj, (tuple, list)):
            for item in obj:
                walk(item)

    for v in (*vars(bigm).values(), *vars(bigm.sd).values()):
        walk(v)
    return total


@pytest.mark.parametrize("p_dtype", ("fp8", "bf16"))
@pytest.mark.parametrize(
    "mode, comm_dtype, ar_gather, act_dtype, h_dtype, inter_dim, exp_rs, exp_ar, exp_yg8",
    [
        ("ag_rs", "fp8", "auto", "fp4", None, 512, "fp8", "bf16", False),
        ("ag_rs", "bf16", "auto", "fp8", None, 512, "bf16", "bf16", False),
        ("ag_rs", "fp8", "auto", "fp8", None, 1024, "fp8", "bf16", False),
        ("ag_rs", "fp8", "auto", "fp8", "fp4", 1024, "fp8", "bf16", False),
        ("ar", "fp8", "auto", "fp4", None, 512, "fp8", "fp8", True),
        ("ar", "fp8", "bf16", "fp4", None, 512, "fp8", "bf16", False),
        ("ar", "bf16", "auto", "fp4", None, 512, "bf16", "bf16", False),
        ("ar", "fp8", "auto", "fp8", None, 1024, "fp8", "fp8", True),
        ("ar", "int4", "auto", "fp8", "fp4", 512, "int4", "int4", True),
    ],
)
def test_bigm_need_matches_bigm_allocations(
    monkeypatch,
    mode,
    comm_dtype,
    ar_gather,
    act_dtype,
    h_dtype,
    inter_dim,
    exp_rs,
    exp_ar,
    exp_yg8,
    p_dtype,
):
    _patch_bigm_cpu(monkeypatch)
    cfg = legacy.MegaMoeTPConfig(
        rank=0,
        world_size=4,
        model_dim=512,
        inter_dim=inter_dim,
        experts=33,
        topk=5,
        max_local_tokens=128,
        activation=ActivationType.Swiglu,
        comm_mode=mode,
        comm_dtype=comm_dtype,
        ar_gather=ar_gather,
        act_dtype=act_dtype,
        h_dtype=h_dtype,
        p_dtype=p_dtype,
    )
    w = torch.zeros(1, dtype=torch.uint8)
    bigm = legacy.MegaMoeTP(cfg, w1=w, w1_scale=w, w2=w, w2_scale=w).bigm()
    assert (bigm.rs_fmt, bigm.ar_fmt, bigm.yg8) == (exp_rs, exp_ar, exp_yg8)
    assert bigm_need(cfg, device=bigm.device) == MemoryNeed(
        device=_owned_device_bytes(bigm), symmetric=bigm.sd.storage.nbytes
    )


@pytest.mark.parametrize(
    "capacity, peak_groups", [(32_832, 64), (131_136, 128), (2_097_216, 1024)]
)
def test_bigm_workspace_covers_intermediate_padded_batches(capacity, peak_groups):
    from aiter.ops.flydsl.kernels.mega_moe_tp.bigm_v2_sort import (
        bigm_sort_launch,
        bigm_sort_workspace_groups,
    )

    # The next padded batch crosses the chunk boundary and reduces the live
    # group count, while the workspace still covers the preceding batch.
    assert bigm_sort_workspace_groups(capacity) == peak_groups
    assert bigm_sort_launch(capacity - 64, 385, 1, 0)[1] == peak_groups
    assert bigm_sort_launch(capacity, 385, 1, 0)[1] < peak_groups


def test_bigm_p8_capacity_rebalances_before_clamping():
    from aiter.ops.flydsl.kernels.mega_moe_tp.bigm_compute import bigm_p8_plan
    from aiter.ops.flydsl.kernels.mega_moe_tp.bigm_v2_gemm import DROP_OFF

    capacity, widths = bigm_p8_plan(3584, 8192 * 8, 16, 8)
    assert capacity == 8192 * 8
    assert widths == (1536, 1536, 512)

    requested = 16384 * 8
    capacity, widths = bigm_p8_plan(3584, requested, 16, 8)
    step = 64 * 8
    assert 8192 * 8 <= capacity < requested and capacity % step == 0
    assert sum(widths) == 3584 and all(width % 512 == 0 for width in widths)
    assert capacity * 16 * max(widths) < DROP_OFF
    assert (capacity + step) * 16 * max(widths) >= DROP_OFF

    capacity, widths = bigm_p8_plan(3584, 8192 * 8, 16, 8, p_dtype="bf16")
    assert capacity == 43008
    assert sum(widths) == 3584
    assert capacity * 16 * max(widths) * 2 < DROP_OFF
    assert (capacity + step) * 16 * max(widths) * 2 >= DROP_OFF


def test_bigm_capacity_also_limits_bf16_row_offsets():
    from aiter.ops.flydsl.kernels.mega_moe_tp.bigm_compute import bigm_p8_plan

    hidden = 8192
    step = 64 * 8
    requested = 16384 * 8
    capacity, _ = bigm_p8_plan(hidden, requested, 4, 8)
    assert capacity == requested - step
    assert capacity * hidden * 2 < 1 << 31


@pytest.mark.parametrize(
    "hidden,topk,p_dtype,requested,limit",
    [(8192, 4, "fp8", 16384, 16320), (3584, 16, "bf16", 8192, 5376)],
)
def test_bigm_capacity_requires_opt_in_to_lower(
    monkeypatch, hidden, topk, p_dtype, requested, limit
):
    _patch_bigm_cpu(monkeypatch, world_size=8)
    cfg = legacy.MegaMoeTPConfig(
        rank=0,
        world_size=8,
        model_dim=hidden,
        inter_dim=512,
        experts=33,
        topk=topk,
        max_local_tokens=requested,
        act_dtype="fp8",
        p_dtype=p_dtype,
    )
    w = torch.zeros(1, dtype=torch.uint8)
    weights = {"w1": w, "w1_scale": w, "w2": w, "w2_scale": w}
    with pytest.raises(
        ValueError, match=f"max_local_tokens={requested} exceeds big-M capacity {limit}"
    ):
        legacy.MegaMoeTP(cfg, **weights)

    layer = legacy.MegaMoeTP(dataclasses.replace(cfg, fit_max_local=True), **weights)
    assert layer.max_local_tokens == limit
    with pytest.raises(ValueError, match=f"exceed max_local_tokens={limit}"):
        layer.prepare([limit + 1])


def test_mega_moe_tp_rejects_int8_wire(monkeypatch):
    _patch_bigm_cpu(monkeypatch)
    cfg = legacy.MegaMoeTPConfig(
        rank=0,
        world_size=4,
        model_dim=512,
        inter_dim=512,
        experts=33,
        topk=5,
        max_local_tokens=128,
        comm_dtype="int8",
    )
    w = torch.zeros(1, dtype=torch.uint8)
    with pytest.raises(ValueError, match="unsupported comm_dtype='int8'"):
        legacy.MegaMoeTP(cfg, w1=w, w1_scale=w, w2=w, w2_scale=w)
    with pytest.raises(ValueError, match="unsupported comm_dtype='int8'"):
        bigm_need(cfg)


def test_bigm_fits_lds_and_cu_guard(monkeypatch):
    from aiter.ops.flydsl.kernels.mega_moe_tp.bigm_compute import bigm_fits

    # BigM v2 occ=2 LDS cap (80 KiB) fits D<=6144 with FP4/FP8 and rejects oversized D
    # (e.g. D=16384 exceeds the occ=2 LDS budget) as well as unaligned shapes.
    assert bigm_fits(6144, 3072, True)
    assert bigm_fits(6144, 3072, False)
    assert not bigm_fits(16384, 512, True)
    assert not bigm_fits(768, 512, False, comm_dtype="int4")
    _patch_bigm_cpu(monkeypatch, world_size=2, cu=256)
    cfg = legacy.MegaMoeTPConfig(
        rank=0,
        world_size=2,
        model_dim=16384,
        inter_dim=512,
        experts=33,
        topk=5,
        max_local_tokens=128,
        activation=ActivationType.Swiglu,
        act_dtype="fp8",
        fit_max_local=True,
    )
    w = torch.zeros(1, dtype=torch.uint8)
    assert legacy.MegaMoeTP(cfg, w1=w, w1_scale=w, w2=w, w2_scale=w).bigm_m == 0
    _patch_bigm_cpu(monkeypatch, world_size=4, cu=304)
    cfg_cu = legacy.MegaMoeTPConfig(
        rank=0,
        world_size=4,
        model_dim=512,
        inter_dim=512,
        experts=33,
        topk=5,
        max_local_tokens=128,
        activation=ActivationType.Swiglu,
    )
    with pytest.raises(ValueError, match="at most 256 CUs"):
        legacy.MegaMoeTP(cfg_cu, w1=w, w1_scale=w, w2=w, w2_scale=w).bigm()


@pytest.mark.parametrize(
    "tp, bmin, exp_bigm_m",
    [(4, 1024, 65), (8, 257, 33), (8, 505, 33), (8, 256, None)],
)
def test_fp8_explicit_bigm_min_tokens(monkeypatch, tp, bmin, exp_bigm_m):
    _patch_bigm_cpu(monkeypatch, world_size=tp)
    cfg = legacy.MegaMoeTPConfig(
        rank=0,
        world_size=tp,
        model_dim=512,
        inter_dim=512,
        experts=33,
        topk=5,
        max_local_tokens=512,
        activation=ActivationType.Swiglu,
        act_dtype="fp8",
        bigm_min_tokens=bmin,
    )
    w = torch.zeros(1, dtype=torch.uint8)
    if exp_bigm_m is None:
        with pytest.raises(ValueError, match="bigm_min_tokens"):
            legacy.MegaMoeTP(cfg, w1=w, w1_scale=w, w2=w, w2_scale=w)
    else:
        mtp = legacy.MegaMoeTP(cfg, w1=w, w1_scale=w, w2=w, w2_scale=w)
        assert mtp.bigm_m == exp_bigm_m and mtp.engine.mmax == exp_bigm_m - 1


@pytest.mark.parametrize("mode", ["ag_rs", "ar"])
def test_bigm_prepare_non_pad_and_chunks(monkeypatch, mode):
    _patch_bigm_cpu(monkeypatch, world_size=4)
    cfg = legacy.MegaMoeTPConfig(
        rank=0,
        world_size=4,
        model_dim=512,
        inter_dim=512,
        experts=33,
        topk=5,
        max_local_tokens=65,
        activation=ActivationType.Swiglu,
        comm_mode=mode,
        act_dtype="fp8",
    )
    w = torch.zeros(1, dtype=torch.uint8)
    mtp = legacy.MegaMoeTP(cfg, w1=w, w1_scale=w, w2=w, w2_scale=w)
    bigm = mtp.bigm()
    monkeypatch.setattr(bigm, "io_rows_per_kernel", lambda lo, hi: [128])
    monkeypatch.setattr(bigm, "precompile", lambda *a, **kw: None)
    seen = []
    monkeypatch.setattr(
        bigm,
        "_moe",
        lambda x, tw, ids, out, tail, local, gather=False, full=None: (
            seen.append((x.shape[0], full is not None))
            or torch.zeros(
                (x.shape[0] * (4 if mode == "ar" else 1), x.shape[1]), dtype=x.dtype
            )
        ),
    )
    with mock.patch("torch.cuda.synchronize"):
        mtp.prepare([65])
    assert bigm._plan(128 * 4)[0] == (512,) and seen == [(128, False)]
    with pytest.raises(ValueError, match="exceed max_local_tokens=65"):
        mtp.prepare([66])
    cfg2 = legacy.MegaMoeTPConfig(
        rank=0,
        world_size=4,
        model_dim=512,
        inter_dim=512,
        experts=33,
        topk=5,
        max_local_tokens=256,
        activation=ActivationType.Swiglu,
        act_dtype="fp8",
    )
    mtp2 = legacy.MegaMoeTP(cfg2, w1=w, w1_scale=w, w2=w, w2_scale=w)
    b2 = mtp2.bigm()
    monkeypatch.setattr(b2, "io_rows_per_kernel", lambda lo, hi: [128])
    monkeypatch.setattr(b2, "precompile", lambda *a, **kw: None)
    monkeypatch.setattr(b2, "_moe", lambda x, *a, **kw: torch.zeros_like(x))
    seen_chunks = []
    monkeypatch.setattr(b2, "prepare_chunks", lambda mps: seen_chunks.extend(mps))
    with mock.patch("torch.cuda.synchronize"):
        mtp2.prepare([65])
    assert {128, 192, 256}.issubset(set(seen_chunks))


def test_bigm_padding_cleared_and_gather_rows_checks(monkeypatch):
    from aiter.ops.flydsl.kernels.mega_moe_tp import bigm_compute as bc

    _patch_bigm_cpu(monkeypatch, world_size=4)
    cfg = legacy.MegaMoeTPConfig(
        rank=0,
        world_size=4,
        model_dim=512,
        inter_dim=512,
        experts=33,
        topk=5,
        max_local_tokens=128,
        activation=ActivationType.Swiglu,
    )
    w = torch.zeros(1, dtype=torch.uint8)
    bigm = legacy.MegaMoeTP(cfg, w1=w, w1_scale=w, w2=w, w2_scale=w).bigm()
    with pytest.raises(ValueError, match="2D"):
        bigm.gather_rows(torch.zeros((4, 2, 256), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="cpu"):
        bigm.gather_rows(torch.zeros((4, 512), dtype=torch.bfloat16, device="meta"))

    # Misaligned contiguous BF16 view must be copied to 16-byte-aligned storage before launch.
    base = torch.zeros(4 * 512 + 1, dtype=torch.bfloat16)
    misaligned = base[1:].view(4, 512)
    assert misaligned.is_contiguous() and misaligned.data_ptr() % 16 != 0
    seen_calls, seen_devs, seen_streams = [], [], []

    @contextlib.contextmanager
    def _rec_dev(d):
        seen_devs.append(d)
        yield

    monkeypatch.setattr(torch.cuda, "device", _rec_dev)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda d=None: seen_streams.append(d) or "strm"
    )
    monkeypatch.setattr(bc, "_compile_gather_rows_kernel", lambda *a: "gr_launch")
    monkeypatch.setattr(
        bigm,
        "_run",
        lambda launch, args, msg=None: seen_calls.append((launch, args[3], args[-1])),
    )
    bigm.gather_rows(misaligned)
    assert seen_calls and seen_calls[0][0] == "gr_launch"
    assert seen_calls[0][1] % 16 == 0 and seen_calls[0][2] == "strm"
    assert seen_devs == [bigm.device] and seen_streams == [bigm.device]

    # Arena-aliasing input must be cloned before both collective and local writes.
    arena_lo = bigm.sd.storage.data_ptr()
    arena_hi = arena_lo + bigm.sd.storage.nbytes
    bigm.gather_rows(bigm._brows_out[:4])
    alias_ptr = seen_calls[-1][1]
    assert not (arena_lo <= alias_ptr < arena_hi)

    bigm._brows_out[:8].copy_(torch.arange(8 * 512, dtype=torch.bfloat16).view(8, 512))
    overlap = bigm._brows_out.reshape(-1)[1 : 4 * 512 + 1].view(4, 512)
    expected = overlap.clone()
    out_local = bigm.gather_rows(overlap, local=True)
    assert torch.equal(out_local[:4], expected)

    # Simulate stale tokens left in rows 65..127 (e.g. from a captured 100-row replay).
    xp, twp, idp, rp, _, _ = bigm._pads
    xp[65:128].fill_(3.0)
    twp[65:128].fill_(2.0)
    idp[65:128].fill_(7)
    rp[65:128].fill_(5.0)
    seen = []
    monkeypatch.setattr(
        bigm,
        "_moe",
        lambda x, tw, ids, out, tail, *a, **kw: seen.append(
            (
                float(x[65:].abs().max()),
                float(tw[65:].abs().max()),
                int(ids[65:].min()),
                int(ids[65:].max()),
                float(tail[0][65:].abs().max()),
            )
        )
        or (
            torch.zeros_like(x),
            torch.zeros(bigm.Tmax, bigm.H, dtype=torch.uint8),
            torch.zeros(bigm.Tmax),
        ),
    )
    x = torch.ones((65, 512), dtype=torch.bfloat16)
    tw = torch.ones((65, 5), dtype=torch.float32)
    ids = torch.zeros((65, 5), dtype=torch.int32)
    res = torch.ones((65, 512), dtype=torch.bfloat16)
    bigm.moe(
        x, tw, ids, tail=(res, res.clone(), torch.ones((512,), dtype=torch.bfloat16))
    )
    assert seen == [(0.0, 0.0, -1, -1, 0.0)]


@pytest.mark.parametrize("rep_rows", [[64, 128], [64]])
def test_bigm_prepare_tp1_ar(monkeypatch, rep_rows):
    from aiter.ops.flydsl.kernels.mega_moe_tp import bigm_compute as bc

    _patch_bigm_cpu(monkeypatch, world_size=1)
    cfg = legacy.MegaMoeTPConfig(
        rank=0,
        world_size=1,
        model_dim=512,
        inter_dim=512,
        experts=33,
        topk=5,
        max_local_tokens=128,
        activation=ActivationType.Swiglu,
        comm_mode="ar",
        bigm_min_tokens=64,
    )
    w = torch.zeros(1, dtype=torch.uint8)
    mtp = legacy.MegaMoeTP(cfg, w1=w, w1_scale=w, w2=w, w2_scale=w)
    bigm = mtp.bigm()
    monkeypatch.setattr(bigm, "io_rows_per_kernel", lambda lo, hi: rep_rows)
    pre = []
    monkeypatch.setattr(
        bigm,
        "precompile",
        lambda rows, tailq, xl=False: pre.append((tuple(rows), tailq, xl)),
    )
    warmed_xl = []
    monkeypatch.setattr(
        bigm,
        "_moe",
        lambda x, tw, ids, out, tail, local, gather=False, full=None: (
            warmed_xl.append((x.shape[0], full is not None)) or torch.zeros_like(x)
        ),
    )
    with mock.patch("torch.cuda.synchronize"):
        mtp.prepare([65])
    assert any(not xl for _, _, xl in pre) and any(xl for _, _, xl in pre)
    assert any(not is_xl for _, is_xl in warmed_xl) and any(
        is_xl for _, is_xl in warmed_xl
    )

    # Distinct dev indices produce distinct compiled-handle launchers.
    monkeypatch.setattr(
        bc, "compile_bigm_v2_kernel", lambda *a, dev=0, **kw: (("k", dev), None, None)
    )
    assert bigm._io_launch(64, 3, xl=False) == ("k", 0)
    monkeypatch.setattr(bigm, "device", torch.device("cuda", 3))
    assert bigm._io_launch(64, 3, xl=False) == ("k", 3)


def test_bigm_h_dtype_validation_and_lds(monkeypatch):
    from aiter.ops.flydsl.kernels.mega_moe_tp.bigm_v2_gemm import (
        MAX_LDS_OCC2,
        BigMV2LdsLayout,
        default_d_windows,
    )

    _patch_bigm_cpu(monkeypatch, world_size=4)
    w = torch.zeros(1, dtype=torch.uint8)
    # The precision options follow the existing positional arguments.
    fields = [f.name for f in dataclasses.fields(legacy.MegaMoeTPConfig)]
    assert fields[-2:] == ["h_dtype", "p_dtype"]
    pos_cfg = legacy.MegaMoeTPConfig(
        0,
        4,
        512,
        512,
        33,
        5,
        128,
        ActivationType.Silu,
        None,
        None,
        None,
        "ag_rs",
        "bf16",
        "auto",
        "dynamic",
        "fp4",
        512,
    )
    assert pos_cfg.a16_max_tokens == 512 and pos_cfg.h_dtype == "auto"
    assert pos_cfg.p_dtype == "fp8"
    bad_cfg = dataclasses.replace(pos_cfg, p_dtype="fp16")
    with pytest.raises(ValueError, match="p_dtype"):
        legacy.MegaMoeTP(bad_cfg, w1=w, w1_scale=w, w2=w, w2_scale=w)
    for bad_h, act in (("fp16", "fp8"), ("fp8", "fp4")):
        cfg = legacy.MegaMoeTPConfig(
            rank=0,
            world_size=4,
            model_dim=512,
            inter_dim=512,
            experts=33,
            topk=5,
            max_local_tokens=128,
            activation=ActivationType.Silu,
            act_dtype=act,
            h_dtype=bad_h,
        )
        with pytest.raises(ValueError, match="h_dtype"):
            legacy.MegaMoeTP(cfg, w1=w, w1_scale=w, w2=w, w2_scale=w)

    # h_dtype="fp4" halves intermediate H tile bytes and fits resident in LDS (<= 80 KiB occ=2).
    from aiter.ops.flydsl.kernels.mega_moe_tp.bigm_v2_gemm import hq_tile_bytes

    max_w = max(default_d_windows(5120))
    lay_h8 = BigMV2LdsLayout(5120, 640, max_w, "fp8", "fp8")
    lay_h4 = BigMV2LdsLayout(5120, 640, max_w, "fp8", "fp4")
    lay_h8_big = BigMV2LdsLayout(6144, 768, max(default_d_windows(6144)), "fp8", "fp8")
    assert hq_tile_bytes(640, "fp4") == hq_tile_bytes(640, "fp8") // 2
    assert lay_h4.h_resident_lds and not lay_h4.h_xs_overlay
    assert lay_h8.h_resident_lds and lay_h8.h_xs_overlay
    assert not lay_h8_big.h_resident_lds
    assert lay_h4.total_bytes <= MAX_LDS_OCC2 and lay_h8.total_bytes <= MAX_LDS_OCC2


def test_bigm_generalized_kernel_configs_and_yg8_direct_out(monkeypatch):
    from aiter.ops.flydsl.kernels.mega_moe_tp import bigm_compute as bc
    from aiter.ops.flydsl.kernels.mega_moe_tp.bigm_v2_gemm import default_d_windows
    from aiter.ops.flydsl.kernels.mega_moe_tp.bigm_v2_kernel import (
        compile_bigm_v2_kernel,
    )

    wins = default_d_windows(5120)
    fn_h8, _, _ = compile_bigm_v2_kernel(
        model_dim=5120,
        inter_dim=640,
        num_experts=385,
        topk=7,
        tp=1,
        windows=wins,
        a_dtype="fp8",
        h_dtype="fp8",
        rs_fmt="fp8",
        ar_fmt="bf16",
        act="silu",
        swiglu_limit=float("inf"),
        tailq=0,
        dev=0,
    )
    fn_h4, _, _ = compile_bigm_v2_kernel(
        model_dim=5120,
        inter_dim=640,
        num_experts=385,
        topk=7,
        tp=1,
        windows=wins,
        a_dtype="fp8",
        h_dtype="fp4",
        rs_fmt="int4",
        ar_fmt="int4",
        act="silu",
        swiglu_limit=float("inf"),
        tailq=3,
        input_ag=False,
        dev=0,
    )
    assert fn_h8 is not fn_h4

    # comm_dtype="fp8" + ar_gather="auto" enables YG8 without matching _int8 CSV rows
    # and writes directly into caller out= (skipping _kcopy) on PAD-aligned ar batches
    # when out does not overlap the input activations or route masks.
    _patch_bigm_cpu(monkeypatch, world_size=4)
    cfg = legacy.MegaMoeTPConfig(
        rank=0,
        world_size=4,
        model_dim=512,
        inter_dim=512,
        experts=33,
        topk=5,
        max_local_tokens=128,
        activation=ActivationType.Silu,
        comm_mode="ar",
        comm_dtype="fp8",
        ar_gather="auto",
        act_dtype="fp8",
    )
    w = torch.zeros(1, dtype=torch.uint8)
    bigm = legacy.MegaMoeTP(cfg, w1=w, w1_scale=w, w2=w, w2_scale=w).bigm()
    assert bigm.yg8 and bigm.ar_fmt == "fp8"
    # Pre-allocated _ar_out guarantees AR graph capture with out=x never cold-allocates.
    assert bigm._ar_out is not None and bigm._ar_out.shape == (bigm.Tmax, bigm.H)
    seen_out, kcopy_called = [], []
    internal = bigm._ar_out[:256]
    monkeypatch.setattr(bc, "_kcopy", lambda dst, src: kcopy_called.append((dst, src)))
    monkeypatch.setattr(
        bigm,
        "_moe",
        lambda x, tw, ids, out, tail, local, gather=False, full=None: (
            seen_out.append(out) or (internal if out is None else out)
        ),
    )
    x = torch.zeros((64, 512), dtype=torch.bfloat16)
    tw = torch.zeros((64, 5), dtype=torch.float32)
    ids = torch.zeros((64, 5), dtype=torch.int32)
    x_full = torch.zeros((256, 512), dtype=torch.bfloat16)
    out = torch.empty((256, 512), dtype=torch.bfloat16)
    ret = bigm.moe(x, tw, ids, out=out, gather=True, full=(x_full, tw, ids))
    assert ret is out and seen_out == [out] and not kcopy_called

    # Overlapping storage (identical or shifted contiguous view of replicated x_full) —
    # including during CUDA graph capture — must reuse pre-allocated _ar_out + _kcopy
    # without allocating a new output tensor.
    buf = torch.zeros((260, 512), dtype=torch.bfloat16)
    x_view, out_shift = buf[:256], buf[2:258]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    # The output can overlap the replicated IDs while x remains disjoint.
    ids_view = out.view(torch.int32).flatten()[: 256 * 5].view(256, 5)
    for ov_x, ov_ids, ov_out in (
        (x_full, ids, x_full),
        (x_view, ids, out_shift),
        (x_full, ids_view, out),
    ):
        seen_out.clear()
        kcopy_called.clear()
        ret = bigm.moe(x, tw, ids, out=ov_out, gather=True, full=(ov_x, tw, ov_ids))
        assert (
            ret is ov_out
            and seen_out == [None]
            and kcopy_called == [(ov_out, internal)]
        )


@pytest.mark.parametrize("code", [0, 1, 2, 4, 8, 12])
def test_bigm_watchdog_reports_the_public_error_bit(code):
    small_flag = torch.tensor([4], dtype=torch.int32)
    bigm_flag = torch.tensor([code], dtype=torch.int32)
    layer = types.SimpleNamespace(
        engine=types.SimpleNamespace(error_flag=lambda: small_flag),
        engine16=None,
        _bigm=types.SimpleNamespace(error_flag=lambda: bigm_flag),
    )
    expected = small_flag | (legacy.ERR_BIGM if code else 0)
    torch.testing.assert_close(legacy.MegaMoeTP.error_flag(layer), expected)


def test_compile_bigm_kernel_cached_per_device():
    from aiter.ops.flydsl.kernels.mega_moe_tp import bigm_v2_kernel as kmod

    k0, _, _ = kmod.compile_bigm_v2_kernel(
        model_dim=512,
        inter_dim=256,
        num_experts=33,
        topk=5,
        tp=1,
        windows=(512,),
        tailq=0,
        dev=0,
    )
    k1, _, _ = kmod.compile_bigm_v2_kernel(
        model_dim=512,
        inter_dim=256,
        num_experts=33,
        topk=5,
        tp=1,
        windows=(512,),
        tailq=0,
        dev=1,
    )
    k0_again, _, _ = kmod.compile_bigm_v2_kernel(
        model_dim=512,
        inter_dim=256,
        num_experts=33,
        topk=5,
        tp=1,
        windows=(512,),
        tailq=0,
        dev=0,
    )
    assert k0 is k0_again and k0 is not k1


def test_bigm_trace_pointer_is_bound_at_launch(monkeypatch):
    from aiter.ops.flydsl.kernels.mega_moe_tp import bigm_compute as bc

    _patch_bigm_cpu(monkeypatch, world_size=1)
    stream = types.SimpleNamespace(cuda_stream=0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: stream)
    monkeypatch.setattr(bc, "per_1x32_mx_quant", lambda *a, **kw: None)
    cfg = legacy.MegaMoeTPConfig(
        rank=0,
        world_size=1,
        model_dim=512,
        inter_dim=256,
        experts=33,
        topk=4,
        max_local_tokens=64,
        comm_mode="ar",
        act_dtype="fp8",
    )
    w = torch.zeros(1, dtype=torch.uint8)
    bigm = legacy.MegaMoeTP(cfg, w1=w, w1_scale=w, w2=w, w2_scale=w).bigm()
    monkeypatch.setattr(bigm, "_sort_launch", lambda *a: (None, 0))
    dispatched = []
    monkeypatch.setattr(
        bigm, "_run", lambda launch, args: dispatched.append((launch, args))
    )
    x = torch.zeros((64, 512), dtype=torch.bfloat16)
    weights = torch.zeros((64, 4), dtype=torch.float32)
    ids = torch.zeros((64, 4), dtype=torch.int32)

    pointers = (4096, 8192, 0)
    for ptr in pointers:
        if ptr:
            monkeypatch.setenv("AITER_BIGM_V2_TRACE_PTR", str(ptr))
        else:
            monkeypatch.delenv("AITER_BIGM_V2_TRACE_PTR")
        bigm.moe(x, weights, ids, out=None, gather=True, full=(x, weights, ids))

    fused = [(launch, args) for launch, args in dispatched if launch is not None]
    assert tuple(args[-2] for _, args in fused) == pointers
    assert fused[0][0] is fused[1][0] and fused[0][0] is not fused[2][0]
