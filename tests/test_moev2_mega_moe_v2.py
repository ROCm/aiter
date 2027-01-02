# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Path `mega_moe_v2` against legacy `MegaMoEV2.forward`, on CPU.

A `MegaMoEV2` without its constructor stands in for an instance: its bundle plan is real
(so legacy's own `_route` picks the route) and its small- and large-input runtimes are
fakes; every launch, stream switch and shared-expert launch is recorded. The same calls
run through legacy and through the path: the same steps with the same arguments in the
same order, the same result and the same errors. Also: the hook's arguments, the
template's plans, and engines over fake instances. The EP8 GPU differential is
tests/moe_dispatch/mega_moe_v2_differential.py.
"""

import contextlib
import dataclasses
import types
from unittest import mock

import pytest
import torch
from mori_stand_in import install_mori_stand_in

pytest.importorskip("flydsl")
HAS_MORI = install_mori_stand_in()
requires_mori = pytest.mark.skipif(not HAS_MORI, reason="needs mori")

import flydsl.expr as fx
from moe_dispatch.differential import moev2_mode

from aiter.aot.flydsl import mega_moe as aot
from aiter.jit.utils.chip_info import get_gfx
from aiter.moev2 import engine as eng
from aiter.moev2 import paths
from aiter.moev2.migration import mega_moe_v2 as path
from aiter.moev2.problem import ParallelSpec
from aiter.moev2.segments import mega_moe_v2 as seg_mod
from aiter.moev2.segments.base import MemoryNeed
from aiter.moev2.segments.mega_moe_v2 import MegaMoEV2Segment
from aiter.ops.flydsl.kernels.mega_moe import mega_moe_config as cfg
from aiter.ops.flydsl.kernels.mega_moe import mega_moe_v2 as legacy
from aiter.ops.flydsl.kernels.mega_moe.weights import weight_spec

MODEL, INTER, TOPK = 512, 256, 2


class _TorchStream:
    """A torch stream."""

    def __init__(self, name, cuda_stream):
        self.name, self.cuda_stream = name, cuda_stream


CURRENT = _TorchStream("current", 111)
CALLER = _TorchStream("caller", 222)


def _value(v):
    if isinstance(v, torch.Tensor):
        return ("T", v.dtype, tuple(v.shape), v.float().tolist())
    if isinstance(v, (tuple, list)):
        return tuple(_value(x) for x in v)
    if isinstance(v, fx.Stream):
        return ("fx.Stream", v.value)
    if isinstance(v, _TorchStream):
        return ("stream", v.name)
    if isinstance(v, _Shared):
        return ("shared_in", v.rows)
    return v


def _out(log, rows):
    return torch.full((rows, MODEL), float(len(log)))


class _Small:
    def __init__(self, log, mtpr):
        self.log, self.mtpr = log, mtpr

    def forward(
        self, x_bf16, wts, topk_ids, *, stream=None, slice_output=True, shared_in=None
    ):
        self.log.append(
            ("small_m", self.mtpr, _value((x_bf16, wts, topk_ids)), _value(stream),
             slice_output, _value(shared_in))
        )  # fmt: skip
        return _out(self.log, x_bf16.shape[0])

    def w2_dispatch_table(self, w2, w2_scale):
        self.log.append(("small_m.w2_dispatch_table", self.mtpr))

    def shared_in_violation(self):
        return None

    def prepare_shared_in(self):
        pass


class _Large:
    def __init__(self, log, mtpr):
        self.log, self.mtpr = log, mtpr

    def forward(
        self,
        x_bf16,
        wts,
        topk_ids,
        *,
        stream=None,
        slice_output=True,
        max_tokens,
        shared_in=None,
        post_norm=None,
    ):
        self.log.append(
            ("large_m", _value((x_bf16, wts, topk_ids)), _value(stream), slice_output,
             max_tokens, _value(shared_in), _value(post_norm))
        )  # fmt: skip
        return _out(self.log, x_bf16.shape[0])

    def shared_in_violation(self):
        return None

    def prepare_shared_in(self):
        pass


class _Shared:
    """A `SharedExpertInput` (the runtimes take it as it is)."""

    def __init__(self, rows):
        self.rows = rows


def _plan(mtpr, small=None, quant="a8w4", world=8):
    """The fused routes of an EP DeepSeek-V4-Pro-shaped instance (48 experts a rank) of capacity `mtpr`."""
    return cfg.instance_bundle_plan(
        mtpr,
        arch="gfx950",
        num_cu=256,
        world_size=world,
        model_dim=7168,
        inter_dim=3072,
        experts=world * 48,
        topk=6,
        quant=quant,
        swiglu_limit=10.0,
        small_m_mtprs=small,
    )


class _Fake(legacy.MegaMoEV2):
    """An instance without the constructor: the routes record their calls."""

    def __init__(self, plan, quant="a8w4", rank=0, ctor=None, model=MODEL, topk=TOPK):
        self.log = []
        self._bundle_plan = plan
        self.mtpr, self.rank, self.dev = plan.mtpr, rank, torch.device("cpu")
        self.model_dim, self.inter_dim, self.topk = model, INTER, topk
        self._a_dtype = "fp4" if quant == "a4w4" else "fp8"
        self.post_gemm2_rmsnorm, self.w1_gate_up_separated = False, False
        self._m31_full_a4w4 = False
        self._small_m_runtimes = [_Small(self.log, m) for m in plan.small_m_mtprs]
        self._large_m = _Large(self.log, plan.mtpr) if plan.large_m else None
        self.ctor = ctor or {}
        self.combine_wire = self.ctor.get("combine_wire", "auto")
        if ctor:
            self._weight_spec = weight_spec(
                tuple(ctor[k] for k in ("w1", "w1_scale", "w2", "w2_scale"))
            )
        self.preloads = 0

    def preload_aot_bundles(self):
        self.preloads += 1


INSTANCES = {
    # Capacity 128: the small-input route alone (capacity 256).
    "small": lambda **kw: _Fake(_plan(128), **kw),
    # Capacity 1024: small-input capacities 256 and 512, the large-input route above.
    "both": lambda **kw: _Fake(_plan(1024), **kw),
    "both a4w4": lambda **kw: _Fake(_plan(1024, quant="a4w4"), quant="a4w4", **kw),
}


@pytest.fixture
def streams(monkeypatch):
    """The current stream and `torch.cuda.stream` switches, recorded into the
    instance's log (`streams.log`)."""
    state = types.SimpleNamespace(log=None, current=CURRENT)

    @contextlib.contextmanager
    def stream(s):
        state.log.append(("enter", _value(s)))
        before, state.current = state.current, s
        try:
            yield
        finally:
            state.current = before
            state.log.append(("exit", _value(s)))

    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: state.current)
    monkeypatch.setattr(torch.cuda, "stream", stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(path, "get_gfx_runtime", lambda: "gfx950")
    return state


def _inputs(tokens, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(tokens)
    x = torch.randn(tokens, MODEL, generator=g).to(dtype)
    wts = torch.rand(tokens, TOPK, generator=g)
    ids = torch.randint(0, 8, (tokens, TOPK), generator=g, dtype=torch.int32)
    return x, wts, ids


def _both(streams, build, call):
    """`(result or error, log)` of `call(instance)` on legacy and with the path."""
    out = []
    for mode in ("off", path.NAME):
        mega = build()
        streams.log = mega.log
        with moev2_mode(mode):
            try:
                result = call(mega)
            except Exception as exc:  # noqa: BLE001
                result = f"{type(exc).__name__}: {exc}"
        out.append((result if isinstance(result, str) else result.tolist(), mega.log))
    return out


# name: (instance, its arguments, rows, forward arguments, shared_in)
CASES = {
    "small 256": ("small", {}, 5, {"max_tokens": 5}, False),
    "small, zero rows": ("small", {}, 0, {"max_tokens": 0}, False),
    "small, caller stream, full output": (
        "small",
        {},
        5,
        {"max_tokens": 64, "stream": CALLER, "slice_output": False},
        False,
    ),
    "small, fx stream": (
        "small",
        {},
        5,
        {"max_tokens": 5, "stream": fx.Stream(0)},
        False,
    ),
    "small, too many tokens": ("small", {}, 129, {"max_tokens": 129}, False),
    "both, small 256": ("both", {}, 7, {"max_tokens": 100}, False),
    "both, small 512": ("both", {}, 7, {"max_tokens": 300}, False),
    "both, small, caller stream": (
        "both",
        {},
        7,
        {"max_tokens": 256, "stream": CALLER, "slice_output": False},
        False,
    ),
    "both, large": ("both", {}, 7, {"max_tokens": 600}, False),
    "both, large, caller stream, full output": (
        "both",
        {},
        7,
        {"max_tokens": 1024, "stream": CALLER, "slice_output": False},
        False,
    ),
    "both a4w4, large": ("both a4w4", {}, 7, {"max_tokens": 600}, False),
    "both, zero rows": ("both", {}, 0, {"max_tokens": 4}, False),
    "max_tokens below the rows": ("both", {}, 7, {"max_tokens": 6}, False),
    "max_tokens above the capacity": ("both", {}, 7, {"max_tokens": 2048}, False),
    "shared, small": ("both", {}, 7, {"max_tokens": 100}, True),
    "shared, large": ("both", {}, 7, {"max_tokens": 600}, True),
    "shared, large, full output": (
        "both",
        {},
        7,
        {"max_tokens": 600, "slice_output": False},
        True,
    ),
    "shared, large, caller stream": (
        "both",
        {},
        7,
        {"max_tokens": 600, "stream": CALLER},
        True,
    ),
    "shared, small instance": ("small", {}, 5, {"max_tokens": 5}, True),
    "shared, zero rows": ("both", {}, 0, {"max_tokens": 4}, True),
    "norm weight without the norm": (
        "both",
        {},
        7,
        {"max_tokens": 600, "post_gemm2_rms_weight": torch.ones(MODEL).bfloat16()},
        False,
    ),
}


@pytest.mark.parametrize("name", list(CASES))
def test_forward_matches_legacy(streams, name):
    instance, ctor, tokens, kwargs, shared = CASES[name]
    kwargs = dict(kwargs)
    x, wts, ids = _inputs(tokens)

    def call(mega):
        if shared:
            kwargs["shared_in"] = _Shared(tokens)
        return mega.forward(x, wts, ids, **kwargs)

    (ref, ref_log), (out, v2_log) = _both(
        streams, lambda: INSTANCES[instance](**ctor), call
    )
    assert out == ref
    assert v2_log == ref_log
    if not isinstance(ref, str):
        assert ref_log, name


@pytest.mark.parametrize(
    "bad",
    [
        "x fp32",
        "x non-contiguous",
        "wts fp16",
        "ids int64",
        "ids non-contiguous",
        "wts shape",
    ],
)
def test_forward_inputs_are_checked(bad):
    """The fused runtimes' forward() refuses one rank's malformed inputs (check_forward_inputs)."""
    from aiter.ops.flydsl.kernels.mega_moe.weights import check_forward_inputs

    x, wts, ids = _inputs(4)
    if bad == "x fp32":
        x = x.float()
    elif bad == "x non-contiguous":
        x = torch.cat([x, x], dim=1)[:, ::2]
    elif bad == "wts fp16":
        wts = wts.half()
    elif bad == "ids int64":
        ids = ids.long()
    elif bad == "wts shape":
        wts = wts[:, :1].contiguous()
    else:
        ids = torch.cat([ids, ids], dim=1)[:, ::2]
    with pytest.raises(ValueError, match="must"):
        check_forward_inputs(
            x, wts, ids, max_rows=4, model_dim=MODEL, topk=TOPK, device=x.device
        )


def test_off_gfx950_stays_legacy(streams, monkeypatch):
    x, wts, ids = _inputs(3)
    mega = INSTANCES["small"]()
    streams.log = mega.log
    monkeypatch.setattr(path, "get_gfx_runtime", lambda: "gfx942")
    runs = []
    with moev2_mode(path.NAME), mock.patch.object(path, "run", runs.append):
        mega.forward(x, wts, ids, max_tokens=3)
    assert runs == [] and mega.log[-2][0] == "small_m"


def test_post_norm_stays_legacy(streams):
    """The path has no post-GEMM2 RMSNorm: a norm instance runs legacy, the norm on its large-input route."""
    x, wts, ids = _inputs(3)
    mega = INSTANCES["both"]()
    mega.post_gemm2_rmsnorm = True
    streams.log = mega.log
    weight = torch.ones(MODEL, dtype=torch.bfloat16)
    with moev2_mode(path.NAME), mock.patch.object(paths, "route_to_v2") as route:
        mega.forward(x, wts, ids, max_tokens=600, post_gemm2_rms_weight=weight)
    route.assert_not_called()
    (large,) = (entry for entry in mega.log if entry[0] == "large_m")
    assert large[-1] == _value((weight, 1e-6))


def test_hook_passes_every_argument(streams):
    x, wts, ids = _inputs(3)
    shared = object()
    seen = []
    fake_path = types.SimpleNamespace(run=lambda call: seen.append(call) or "out")
    mega = INSTANCES["both"]()
    with moev2_mode(path.NAME), mock.patch.object(
        paths, "route_to_v2", side_effect=lambda call, entry: fake_path
    ) as route:
        out = mega.forward(
            x, wts, ids, stream=CALLER, slice_output=False, max_tokens=8,
            shared_in=shared,
        )  # fmt: skip
        assert out == "out"
    assert [c.args[1] for c in route.call_args_list] == ["mega_v2"]
    assert seen == [
        {
            "mega": mega,
            "x": x,
            "wts": wts,
            "topk_ids": ids,
            "stream": CALLER,
            "slice_output": False,
            "max_tokens": 8,
            "shared_in": shared,
        }
    ]
    assert mega.log == []


def test_declined_runs_legacy(streams):
    x, wts, ids = _inputs(3)
    mega = INSTANCES["small"]()
    streams.log = mega.log
    declined = types.SimpleNamespace(run=lambda call: paths.DECLINED)
    with moev2_mode(path.NAME), mock.patch.object(
        paths, "route_to_v2", return_value=declined
    ):
        mega.forward(x, wts, ids, max_tokens=3)
    assert [s[0] for s in mega.log] == ["enter", "small_m", "exit"]


def _meta_weights(epr, model=7168, inter=3072):
    def meta(*shape):
        return torch.empty(shape, dtype=torch.uint8, device="meta")

    return eng.MoeWeights(
        meta(epr, 2 * inter, model // 2),
        meta(epr, model, inter // 2),
        meta(epr * 2 * inter * model // 32),
        meta(epr * model * inter // 32),
    )


def _v4_template(max_tokens, shared=False, weights=None, **kw):
    return path.MegaMoEV2Template(
        weights or _meta_weights(48 + shared),
        world_size=8,
        model_dim=7168,
        inter_dim=3072,
        experts=384,
        topk=6,
        max_tokens_per_rank=max_tokens,
        swiglu_limit=10.0,
        fuse_shared_expert=shared,
        **kw,
    )


@pytest.fixture
def device(monkeypatch):
    """A gfx950 with 256 CUs, as the template reads it."""
    monkeypatch.setattr(path, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    properties = types.SimpleNamespace(multi_processor_count=256)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: properties)


def _plan_routes(plans, plan, mtpr):
    """The `route` each bucket's plan names, checked against the bundle plan's route for its max_tokens."""
    routes = {
        b: p.description.split("route=")[1].split(",")[0] for b, p in plans.items()
    }
    for b, route in routes.items():
        kind, capacity = plan.route_for(min(b, mtpr))
        assert route == f"{kind}:{capacity}", (b, route)
    return routes


def test_template_plans(device):
    template = _v4_template(8192)
    plan = template.bundle_plan()
    assert plan.small_m_mtprs == (256, 512) and plan.large_m
    plans = {b: template.resolve(b, False) for b in eng.buckets(8192)}
    routes = _plan_routes(plans, plan, 8192)
    assert routes[1] == "small_m:256" and routes[8192] == "large_m:8192"
    assert {routes[b] for b in plans if 256 < b <= 512} == {"small_m:512"}
    assert plans[1].stateful[0] is plans[8192].stateful[0]
    assert plans[1].identity != plans[8192].identity
    assert plans[1].output_lifetime == "until_next_forward"
    assert plans[1].optional_side_inputs == {"shared_in"}
    assert plans[1].zero_tokens_ok and plans[1].graph_capturable
    with pytest.raises(NotImplementedError, match="above max_tokens_per_rank=8192"):
        template.resolve(16384, False)
    assert _v4_template(8192).resolve(1, False).identity == plans[1].identity
    wire = _v4_template(8192, combine_wire="bf16").resolve(1, False)
    assert wire.identity != plans[1].identity


def test_template_refuses_a_device_off_gfx950(device, monkeypatch):
    """The engine resolves without `claims`: MegaMoEV2's GEMMs need gfx950."""
    monkeypatch.setattr(path, "get_gfx_runtime", lambda: "gfx942")
    template = _v4_template(8192)
    for call in (template.bundle_plan, lambda: template.resolve(1, False)):
        with pytest.raises(NotImplementedError, match="gfx950; this device is gfx942"):
            call()
    assert template._segment is None


@pytest.mark.parametrize(
    "kw, bucket, route",
    [
        ({}, 1, "small_m:256"),
        ({}, 300, "small_m:512"),
        ({}, 8192, "large_m:8192"),
        ({"shared": True}, 1, "small_m:256"),
        ({"shared": True}, 8192, "large_m:8192"),
        ({"max_tokens": 128}, 128, "small_m:256"),
    ],
)
def test_template_routes(device, kw, bucket, route):
    kw = dict(kw)
    template = _v4_template(kw.pop("max_tokens", 8192), kw.pop("shared", False), **kw)
    p = template.resolve(bucket, False)
    assert f"route={route}" in p.description
    spec = template.spec()
    assert spec.experts == 384 + 8 * template.fuse_shared_expert
    assert spec.topk == 6 + template.fuse_shared_expert
    assert p.optional_side_inputs == (
        frozenset() if template.fuse_shared_expert else {"shared_in"}
    )


@pytest.mark.parametrize(
    "experts, topk, quant, small",
    [
        (128, 3, "a4w4", (256, 512, 1024)),
        (128, 3, "a8w4", (256, 512, 1024)),
        (384, 6, "a8w4", (256, 512)),
    ],
    ids=["draft_a4w4", "draft_a8w4", "target"],
)
def test_template_builds_the_draft_layout_routes(device, experts, topk, quant, small):
    """The V4.1-Flash draft EP8 layout (16 experts a rank, either quant) takes the small-input
    kernel up to 1024 rows a rank, the target's (48 a rank, same dims) up to 512; both take
    the large-input kernel above."""
    template = path.MegaMoEV2Template(
        _meta_weights(experts // 8, model=5120, inter=2304),
        world_size=8,
        model_dim=5120,
        inter_dim=2304,
        experts=experts,
        topk=topk,
        quant=quant,
        max_tokens_per_rank=8192,
        swiglu_limit=10.0,
    )
    plan = template.bundle_plan()
    assert plan.small_m_mtprs == small and plan.large_m
    above = "large_m:8192"
    top = small[-1]
    assert f"route={above}" in template.resolve(8192, False).description
    assert f"route={above}" in template.resolve(top + 1, False).description
    assert "route=small_m:256" in template.resolve(1, False).description
    assert f"route=small_m:{top}" in template.resolve(top, False).description


@pytest.mark.parametrize(
    "spec",
    [
        seg_mod.MegaV2Spec(8, 4096, 4096, 256, 8, "a4w4", 2048),
        seg_mod.MegaV2Spec(4, 4096, 4096, 256, 8, "a4w4", 2048),
    ],
    ids=["muse-spark-ep8", "muse-spark-ep4"],
)
def test_the_spec_plans_what_the_constructor_builds(spec):
    """The spec's plan matches the constructor's (dry run); needs no mori."""
    from aiter.aot.flydsl.dry_run import dry_run

    weights = _meta_weights(
        spec.experts // spec.world_size, model=spec.model_dim, inter=spec.inter_dim
    )
    dev = torch.device("cuda", 0)
    with dry_run("gfx950", 256), seg_mod._counting_shmem(dev, [], spec.world_size):
        fake = [
            torch.empty(t.shape, dtype=t.dtype, device=dev)
            for t in (weights.w1, weights.w1_scale, weights.w2, weights.w2_scale)
        ]
        built = seg_mod._build(spec, 0, *fake)._bundle_plan
    assert built == spec.bundle_plan("gfx950", 256)


def test_the_gpu_differential_counts_every_symmetric_allocation(monkeypatch):
    """The EP8 differential's memory cases count MORI symmetric tensors by the
    allocator on ``mori.shmem``: the dispatch/combine op's heap and MegaMoE's
    shared buffers (``_zeroed_sym``) both allocate through it."""
    import mori.shmem as ms
    from moe_dispatch import mega_moe_v2_differential as differential

    from aiter.ops.flydsl.communication_ops_host_utils import MoriSymmetricHeap
    from aiter.ops.flydsl.kernels import flydsl_dispatch_combine_intranode_op as op

    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(
        torch.cuda, "memory_stats", lambda *a, **k: {"requested_bytes.all.current": 0}
    )
    monkeypatch.setattr(
        ms,
        "mori_shmem_create_tensor",
        lambda shape, dtype: torch.zeros(shape, dtype=dtype),
    )
    heap = object.__new__(MoriSymmetricHeap)  # its constructor needs MORI's PEs
    with differential._allocations() as allocated:
        heap.create_tensor((16,), torch.int32)
        op._zeroed_sym((8,), torch.int32)
    assert (allocated["tensors"], allocated["symmetric"]) == (2, (16 + 8) * 4)


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"max_tokens_per_rank": 1000}, "power of two"),
        ({"experts": 385}, "divisible"),
        (
            {"weights": dataclasses.replace(_meta_weights(48), w2_scale=None)},
            "w2_scale",
        ),
    ],
)
def test_template_checks(kw, match):
    args = {
        "weights": _meta_weights(48),
        "world_size": 8,
        "model_dim": 7168,
        "inter_dim": 3072,
        "experts": 384,
        "topk": 6,
        "max_tokens_per_rank": 1024,
    }
    with pytest.raises(ValueError, match=match):
        path.MegaMoEV2Template(**{**args, **kw})


def test_template_passes_missing_situ_betas_on():
    """The template does not fill in betas for act="situv2": the constructor refuses it."""
    spec = _v4_template(8192, act="situv2").spec()
    assert (spec.situ_beta, spec.situ_linear_beta) == (None, None)


@pytest.mark.parametrize("bias", ["bias1", "bias2"])
def test_template_refuses_biases(bias):
    """The instance has no biases (`_build` and `bind` pass the weights and scales
    only): biased weights are refused, at construction and when bound."""
    biased = dataclasses.replace(
        _meta_weights(48), **{bias: torch.empty(48, 1, device="meta")}
    )
    template = _v4_template(1024)
    with pytest.raises(NotImplementedError, match="no bias1 or bias2"):
        dataclasses.replace(template, weights=biased)
    with pytest.raises(ValueError, match=f"weights.{bias} is"):
        template.check_weights(biased)


class _Group:
    """A `GroupCoordinator` as the engine reads it."""

    def __init__(self, rank, world):
        self.rank_in_group, self.world_size = rank, world
        self.cpu_group = self.device = None


def _gather(gathered, record, group=None):
    gathered[:] = [record] * len(gathered)


def _cpu_weights(epr, model=MODEL, inter=INTER):
    """CPU weights of the geometry's sizes; never read, so left unwritten (untouched
    pages take no memory)."""

    def unwritten(n):
        return torch.empty(n, dtype=torch.uint8)

    n = epr * 2 * inter * model
    return eng.MoeWeights(
        unwritten(n // 2),
        unwritten(epr * model * inter // 2),
        unwritten(n // 32),
        unwritten(epr * model * inter // 32),
    )


def _fake_module(built, small=None):
    """`MegaMoEV2` as the segment calls it: a fake with the bundle plan the constructor
    builds (`small`: other small-input capacities, a plan the template did not
    resolve)."""

    def ctor(**kw):
        spec = seg_mod.MegaV2Spec(
            **{
                k: kw[k]
                for k in (
                    "world_size", "model_dim", "inter_dim", "experts", "topk", "quant",
                    "swiglu_limit", "act", "situ_beta", "situ_linear_beta",
                    "small_m_mtprs", "combine_wire",
                )
            },
            max_tok_per_rank=kw["max_tok_per_rank"],
        )  # fmt: skip
        if small is not None:
            spec = dataclasses.replace(spec, small_m_mtprs=small)
        mega = _Fake(
            spec.bundle_plan("gfx950", 256),
            quant=kw["quant"],
            rank=kw["rank"],
            ctor=kw,
            model=kw["model_dim"],
            topk=kw["topk"],
        )
        built.append(mega)
        return mega

    return types.SimpleNamespace(
        MegaMoEV2=ctor,
        fx=fx,
    )


NEED = MemoryNeed(device=1000, symmetric=24)


def _engine(
    template,
    built,
    world=8,
    rank=3,
    needs=None,
    memory_budget=None,
    max_tokens=None,
    mori_pe=None,
    **kw,
):
    """An engine over fake instances (`needs`: the `instance_need` calls; `max_tokens`:
    the engine's, the template's capacity by default; `mori_pe`: MORI's `(PE, number
    of PEs)`, the engine's rank and world by default)."""
    max_tokens = max_tokens or template.max_tokens_per_rank
    mori_pe = (rank, world) if mori_pe is None else mori_pe
    parallel = ParallelSpec("ep", world, "a2a", "mori", max_tokens, 1)
    needs = [] if needs is None else needs

    def need(spec, weights, device):
        needs.append((spec, weights, device))
        return NEED

    with mock.patch.object(
        seg_mod, "_mega", lambda: _fake_module(built, **kw)
    ), mock.patch.object(seg_mod, "instance_need", need), mock.patch.object(
        seg_mod, "_mori_pe", lambda: mori_pe
    ), mock.patch.object(
        seg_mod, "_weights_off_device", lambda weights, device: []
    ):
        engine = eng.MoeEngine.create(
            template,
            max_tokens=max_tokens,
            parallel=parallel,
            comm=_Group(rank, world),
            capture_max_tokens=16,
            memory_budget=memory_budget,
        )
        engine.prepare()
    return engine


@pytest.mark.parametrize(
    "tokens, kind",
    [(5, "small_m"), (300, "small_m"), (600, "large_m"), (0, "small_m")],
)
def test_engine_runs_the_buckets_route(streams, device, monkeypatch, tokens, kind):
    monkeypatch.setattr("torch.distributed.all_gather_object", _gather)
    layer_a, layer_b = _cpu_weights(48, 7168, 3072), _cpu_weights(48, 7168, 3072)
    template = path.MegaMoEV2Template(
        layer_a,
        world_size=8,
        model_dim=7168,
        inter_dim=3072,
        experts=384,
        topk=6,
        max_tokens_per_rank=1024,
        swiglu_limit=10.0,
    )
    built = []
    engine = _engine(template, built)
    (mega,) = built
    assert mega.ctor["w1"] is layer_a.w1
    assert mega.rank == 3
    engine.capture()
    assert mega.preloads == 1
    mega.log.clear()
    streams.log = mega.log
    g = torch.Generator().manual_seed(tokens)
    x = torch.randn(tokens, 7168, generator=g).to(torch.bfloat16)
    wts = torch.rand(tokens, 6, generator=g)
    ids = torch.randint(0, 384, (tokens, 6), generator=g, dtype=torch.int32)
    agreed = max(tokens, 1) + 7
    out = engine.forward(
        x, ids, wts, weights=layer_b, step=eng.StepInfo(max_tokens_across_ranks=agreed)
    )
    assert mega.w1.data_ptr() == layer_b.w1.data_ptr() and mega.w2 is layer_b.w2
    launches = [s for s in mega.log if s[0] in ("small_m", "large_m")]
    assert len(launches) == 1 and launches[0][0] == kind
    expected = template.max_tokens(eng.bucket_of(agreed))
    # The same forward through legacy, with the bucket's max_tokens.
    v2_log = list(mega.log)
    mega.log.clear()
    with moev2_mode("off"):
        mega.bind_weights(layer_b.w1, layer_b.w1_scale, layer_b.w2, layer_b.w2_scale)
        ref = mega.forward(x, wts, ids, max_tokens=expected)
    assert torch.equal(out, ref) and v2_log == mega.log
    with pytest.raises(ValueError, match="weights.w1"):
        engine.forward(
            x, ids, wts, weights=_cpu_weights(49, 7168, 3072),
            step=eng.StepInfo(max_tokens_across_ranks=agreed),
        )  # fmt: skip


@pytest.mark.parametrize("shared", [False, True])
def test_small_engine_binds_and_runs(streams, device, monkeypatch, shared):
    monkeypatch.setattr("torch.distributed.all_gather_object", _gather)
    epr = 4 + shared
    layer_a, layer_b = _cpu_weights(epr), _cpu_weights(epr)
    template = path.MegaMoEV2Template(
        layer_a,
        world_size=2,
        model_dim=MODEL,
        inter_dim=INTER,
        experts=8,
        topk=TOPK,
        max_tokens_per_rank=16,
        fuse_shared_expert=shared,
    )
    built, appended = [], []

    def append(weights, ids, *, shared_expert_id, routed_per_rank):
        appended.append((shared_expert_id, routed_per_rank))
        col = torch.full((ids.shape[0], 1), shared_expert_id, dtype=ids.dtype)
        return (
            torch.cat([weights, torch.ones(ids.shape[0], 1)], 1),
            torch.cat([ids, col], 1),
        )

    with mock.patch(
        "aiter.moev2.routing.shared_route.append_shared_expert", append
    ), mock.patch.object(seg_mod, "_mega", lambda: _fake_module(built)):
        engine = _engine(template, built, world=2, rank=1)
        (mega,) = built
        engine.capture()
        assert mega.preloads == 1
        assert appended == ([(9, 4)] if shared else [])
        appended.clear()
        assert mega.ctor["experts"] == 8 + 2 * shared
        assert mega.ctor["topk"] == TOPK + shared
        mega.log.clear()
        streams.log = mega.log
        x, wts, ids = _inputs(5)
        out = engine.forward(
            x, ids, wts, weights=layer_b, step=eng.StepInfo(max_tokens_across_ranks=9)
        )
        assert out.shape == (5, MODEL)
        assert mega.w1.data_ptr() == layer_b.w1.data_ptr()
        launches = [s for s in mega.log if s[0] in ("small_m", "large_m")]
        assert [s[:2] for s in launches] == [("small_m", 256)]
        # The launch's top-k ids: the routed ones and, with fuse_shared_expert, the shared slot.
        assert launches[0][2][2][2] == (5, TOPK + shared)
        assert appended == ([(9, 4)] if shared else [])
        engine.release()
    assert template.segment().mega is None


def test_engine_prepares_shared_in_at_its_first_call(streams, device, monkeypatch):
    """The first forward with shared_in prepares the instance for it, then loads its
    kernels again inside it (the routes' launches run outside the instance: this load is
    where its AOT warm-up builds the shared_in kernels); a forward without shared_in, or a
    later one with it, does neither."""
    monkeypatch.setattr("torch.distributed.all_gather_object", _gather)
    layer = _cpu_weights(4)
    template = path.MegaMoEV2Template(
        layer,
        world_size=2,
        model_dim=MODEL,
        inter_dim=INTER,
        experts=8,
        topk=TOPK,
        max_tokens_per_rank=16,
    )
    built = []
    engine = _engine(template, built, world=2, rank=1)
    (mega,) = built
    engine.capture()
    prepared = []
    monkeypatch.setattr(
        mega, "prepare_shared_in", lambda: prepared.append(mega.preloads)
    )
    streams.log = mega.log
    x, wts, ids = _inputs(5)
    step = eng.StepInfo(max_tokens_across_ranks=9)
    for side in ({}, {"shared_in": _Shared(5)}, {"shared_in": _Shared(5)}):
        engine.forward(x, ids, wts, weights=layer, step=step, side_inputs=side)
    assert prepared == [1] and mega.preloads == 2


def test_prepare_refuses_an_instance_unlike_the_plans(streams, device, monkeypatch):
    monkeypatch.setattr("torch.distributed.all_gather_object", _gather)
    template = path.MegaMoEV2Template(
        _cpu_weights(48, 7168, 3072),
        world_size=8,
        model_dim=7168,
        inter_dim=3072,
        experts=384,
        topk=6,
        max_tokens_per_rank=1024,
        swiglu_limit=10.0,
    )
    with pytest.raises(Exception, match="the plans were resolved for"):
        _engine(template, [], small=(256,))


# EP8 Kimi-K3: top-16, SiTUv2.
K3_TEMPLATE = {
    "world_size": 8,
    "model_dim": 3584,
    "inter_dim": 3072,
    "experts": 896,
    "topk": 16,
    "act": aot.K3_ACT,
    "situ_beta": aot.K3_SITU_BETA,
    "situ_linear_beta": aot.K3_SITU_LINEAR_BETA,
}


@pytest.mark.parametrize("mtpr", [8192, 16384, 32768])
def test_template_k3_routes_are_fused(device, mtpr):
    """On EP8 Kimi-K3 each bucket's plan names the small-input route up to 384 tokens,
    above it the large-input route at the instance capacity."""
    template = path.MegaMoEV2Template(
        _meta_weights(112, model=3584, inter=3072),
        max_tokens_per_rank=mtpr,
        **K3_TEMPLATE,
    )
    plan = template.bundle_plan()
    assert plan.large_m
    plans = {b: template.resolve(b, False) for b in eng.buckets(mtpr)}
    for b, route in _plan_routes(plans, plan, mtpr).items():
        if b <= 384:
            assert route == f"small_m:{256 if b <= 256 else 512}", b
        else:
            assert route == f"large_m:{mtpr}", b


def test_template_k3_small_m_matches_the_instance(device):
    """An EP8 Kimi-K3 template of capacity 512 with pinned small-input capacities (no
    large-input route): every bucket's plan names the instance's small-input route."""
    template = path.MegaMoEV2Template(
        _meta_weights(112, model=3584, inter=3072),
        max_tokens_per_rank=512,
        small_m_mtprs=(512,),
        **K3_TEMPLATE,
    )
    plan = template.bundle_plan()
    assert not plan.large_m
    plans = {b: template.resolve(b, False) for b in eng.buckets(512)}
    assert set(_plan_routes(plans, plan, 512).values()) == {"small_m:512"}


def test_engine_builds_the_k3_plan(streams, device, monkeypatch):
    """The segment constructs the EP8 Kimi-K3 instance the plans were resolved for, so
    prepare succeeds."""
    monkeypatch.setattr("torch.distributed.all_gather_object", _gather)
    template = path.MegaMoEV2Template(
        _cpu_weights(112, 3584, 3072),
        max_tokens_per_rank=2048,
        **K3_TEMPLATE,
    )
    built = []
    engine = _engine(template, built)
    (mega,) = built
    assert mega._bundle_plan == template.bundle_plan()
    assert mega._bundle_plan.large_m
    engine.release()


def test_template_checks_the_weights_against_the_geometry():
    """With `fuse_shared_expert` each rank holds the shared slot too: 384 experts over 8
    ranks need 49 local experts, and 48 would read past W1 and W2."""
    with pytest.raises(
        ValueError,
        match=r"weights.w1 has \d+ bytes; 49 local experts \(the routed ones and the "
        r"shared slot\) of model_dim=7168, inter_dim=3072 need \d+",
    ):
        _v4_template(64, shared=True, weights=_cpu_weights(48, 7168, 3072))
    _v4_template(64, shared=True, weights=_cpu_weights(49, 7168, 3072))
    w = _cpu_weights(48, 7168, 3072)
    padded = dataclasses.replace(
        w, w1_scale=torch.empty(w.w1_scale.numel() + 64, dtype=torch.uint8)
    )
    _v4_template(64, weights=padded)  # the scale shuffle pads
    short = dataclasses.replace(w, w2_scale=w.w2_scale[:-1])
    with pytest.raises(ValueError, match="weights.w2_scale .* need at least"):
        _v4_template(64, weights=short)


def test_engine_rejects_an_instance_for_another_world(device):
    template = _v4_template(64)
    segment = template.resolve(1, False).stateful[0]
    ctx = eng.EngineContext(None, 0, 4, None, None)
    with pytest.raises(ValueError, match="for 8 ranks; the group has 4"):
        segment.check_context(ctx)


def test_a_prepared_instance_serves_only_its_rank_of_its_group(
    streams, device, monkeypatch
):
    """An engine dropped without a release leaves its instance to the template's next
    engine."""
    monkeypatch.setattr("torch.distributed.all_gather_object", _gather)
    template = path.MegaMoEV2Template(
        _cpu_weights(4, MODEL),
        world_size=8,
        model_dim=MODEL,
        inter_dim=INTER,
        experts=32,
        topk=TOPK,
        max_tokens_per_rank=64,
    )
    built = []
    _engine(template, built, rank=3)
    segment = template.segment()
    assert segment.mega is built[0] and built[0].ctor["device"] == 0
    with pytest.raises(ValueError, match="for 8 ranks; the group has 4"):
        segment.check_context(eng.EngineContext(None, 3, 4, None, None))
    with pytest.raises(ValueError, match="rank 3's on cuda:0; this rank is 2 in"):
        segment.check_context(eng.EngineContext(None, 2, 8, None, None))
    cuda4 = torch.device("cuda", 4)
    with pytest.raises(ValueError, match="this rank is 3 in the group, on cuda:4"):
        segment.check_context(eng.EngineContext(None, 3, 8, cuda4, None))
    _engine(template, built, rank=3)
    assert segment.mega is built[0] and len(built) == 1


def test_the_engines_group_must_be_mori_s_world(streams, device, monkeypatch):
    """With MORI over 8 ranks, an engine over ranks 4 to 7 is refused before any rank
    enters the constructor (its barriers and peers are MORI's)."""
    monkeypatch.setattr("torch.distributed.all_gather_object", _gather)
    template = path.MegaMoEV2Template(
        _cpu_weights(8, MODEL),
        world_size=4,
        model_dim=MODEL,
        inter_dim=INTER,
        experts=32,
        topk=TOPK,
        max_tokens_per_rank=64,
    )
    built = []
    with pytest.raises(ValueError, match="rank 0 of a 4-rank group, MORI PE 4 of 8"):
        _engine(template, built, world=4, rank=0, mori_pe=(4, 8))
    assert built == [] and template.segment().mega is None


def test_the_construction_weights_must_be_on_the_engines_device(device, monkeypatch):
    """The kernels read them through their pointers on the launch device."""
    monkeypatch.setattr(seg_mod, "_mori_pe", lambda: (3, 8))
    template = path.MegaMoEV2Template(
        _cpu_weights(4, MODEL),
        world_size=8,
        model_dim=MODEL,
        inter_dim=INTER,
        experts=32,
        topk=TOPK,
        max_tokens_per_rank=64,
    )
    with pytest.raises(
        ValueError,
        match=r"weights.w1 is on cpu, .* weights.w2_scale is on cpu; the instance "
        "runs on cuda:0",
    ):
        template.segment().check_context(eng.EngineContext(None, 3, 8, None, None))
    assert template.segment().mega is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_weights_off_device_names_each_tensor_elsewhere():
    on = torch.zeros(1, device="cuda:0")
    weights = types.SimpleNamespace(w1=on, w1_scale=on, w2=torch.zeros(1), w2_scale=on)
    assert seg_mod._weights_off_device(weights, 0) == [("w2", torch.device("cpu"))]
    weights.w2 = on
    assert seg_mod._weights_off_device(weights, 0) == []


def test_the_instance_runs_on_the_engines_device_not_its_rank(
    streams, device, monkeypatch
):
    """A group over GPUs 4 to 7: its first rank runs on cuda:4."""
    monkeypatch.setattr("torch.distributed.all_gather_object", _gather)
    template = path.MegaMoEV2Template(
        _cpu_weights(8, MODEL),
        world_size=4,
        model_dim=MODEL,
        inter_dim=INTER,
        experts=32,
        topk=TOPK,
        max_tokens_per_rank=64,
    )
    built = []
    segment = template.segment()
    segment.expected = None
    with mock.patch.object(seg_mod, "_mega", lambda: _fake_module(built)):
        segment.prepare(eng.EngineContext(None, 0, 4, torch.device("cuda", 4), None))
    assert built[0].ctor["rank"] == 0 and built[0].ctor["device"] == 4


def test_engine_refuses_counts_above_the_instance_capacity(
    streams, device, monkeypatch
):
    """Bucket 32768 holds counts up to 131071: an engine above the capacity resolves
    the capacity's plan, but refuses the agreed count before any launch."""
    monkeypatch.setattr("torch.distributed.all_gather_object", _gather)
    weights = _cpu_weights(4, MODEL)
    template = path.MegaMoEV2Template(
        weights,
        world_size=8,
        model_dim=MODEL,
        inter_dim=INTER,
        experts=32,
        topk=TOPK,
        max_tokens_per_rank=32768,
    )
    built = []
    engine = _engine(template, built, max_tokens=32769)
    (mega,) = built
    assert engine.supports(32768) and not engine.supports(32769)
    engine.capture()
    mega.log.clear()
    with pytest.raises(ValueError, match="does not serve 32769 tokens"):
        engine.forward(
            torch.zeros(1, MODEL, dtype=torch.bfloat16),
            torch.zeros(1, TOPK, dtype=torch.int32),
            torch.ones(1, TOPK),
            weights=weights,
            step=eng.StepInfo(max_tokens_across_ranks=32769),
        )
    assert mega.log == []


def test_abort_drops_a_built_instance(streams, device):
    # After a peer's prepare failure every rank aborts; a retry must build the instance
    # on every rank, as the constructor's collectives need.
    template = path.MegaMoEV2Template(
        _cpu_weights(4),
        world_size=2,
        model_dim=MODEL,
        inter_dim=INTER,
        experts=8,
        topk=TOPK,
        max_tokens_per_rank=16,
    )
    segment = template.segment()
    ctx = eng.EngineContext(None, 1, 2, None, None)
    built = []
    with mock.patch.object(seg_mod, "_mega", lambda: _fake_module(built)):
        segment.prepare(ctx)
        segment.abort()
        assert segment.mega is None
        segment.prepare(ctx)
    assert len(built) == 2 and segment.mega is built[1]


def test_adopted_instance_is_not_released():
    mega = INSTANCES["small"]()
    segment = MegaMoEV2Segment.adopt(mega)
    segment.prepare(eng.EngineContext(None, 0, 1, None, None))
    segment.release()
    assert segment.mega is mega
    segment.abort()
    assert segment.mega is mega
    assert seg_mod.structure(mega._bundle_plan, "auto").small_m == "256"
    assert segment.workspace_bytes() == MemoryNeed()


def _v4_cpu_template():
    return path.MegaMoEV2Template(
        _cpu_weights(48, 7168, 3072),
        world_size=8,
        model_dim=7168,
        inter_dim=3072,
        experts=384,
        topk=6,
        max_tokens_per_rank=1024,
        swiglu_limit=10.0,
    )


def test_engine_memory_is_the_instance_need(streams, device, monkeypatch):
    monkeypatch.setattr("torch.distributed.all_gather_object", _gather)
    template = _v4_cpu_template()
    needs = []
    engine = _engine(template, [], needs=needs)
    assert engine.memory() == NEED
    ((spec, weights, dev),) = needs
    assert spec == template.spec() and weights is template.weights
    assert dev == torch.device("cuda", 0)
    assert template.segment().workspace_bytes() == NEED and len(needs) == 1


def test_memory_budget_refuses_before_any_instance(streams, device, monkeypatch):
    monkeypatch.setattr("torch.distributed.all_gather_object", _gather)
    built = []
    with pytest.raises(eng.MemoryBudgetExceeded, match="1024 bytes per rank"):
        _engine(_v4_cpu_template(), built, memory_budget=NEED.total - 1)
    assert built == []
    engine = _engine(_v4_cpu_template(), built, memory_budget=NEED.total)
    assert len(built) == 1 and engine.memory() == NEED


@pytest.fixture
def dry_device(monkeypatch):
    """`instance_need`'s device: a gfx950 MI355X with 256 CUs."""
    properties = types.SimpleNamespace(
        multi_processor_count=256, name="AMD Instinct MI355X"
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: properties)
    monkeypatch.setattr(seg_mod, "get_gfx_runtime", lambda: "gfx950")
    return torch.device("cuda", 0)


@pytest.mark.parametrize("strided", [False, True])
def test_instance_need_counts_what_the_constructor_holds(dry_device, strided):
    from aiter.ops.flydsl.kernels import flydsl_dispatch_combine_intranode_op as op

    seen = {}

    def ctor(**kw):
        dev = kw["w1"].device
        seen.update(kw, fake=type(kw["w1"]).__name__, strided=kw["w1"].stride())
        buf = torch.empty((10, 3), dtype=torch.float32, device=dev)
        torch.empty(1 << 20, device=dev)  # freed: not held
        return types.SimpleNamespace(
            sym=[
                op.mori_shmem_create_tensor((100,), torch.int32),
                op._zeroed_sym((8,), torch.int64),
            ],
            buf=buf,
            view=buf[:5],
            inner=types.SimpleNamespace(
                tables={"x": buf, "y": torch.empty(7, dtype=torch.uint8, device=dev)}
            ),
            w1=kw["w1"].contiguous(),
            w2=kw["w2"],
        )

    w1 = torch.zeros(6, 4, dtype=torch.uint8)
    weights = eng.MoeWeights(
        w1.t() if strided else w1.t().contiguous(),
        torch.zeros(5, dtype=torch.uint8),
        torch.zeros(3, dtype=torch.uint8),
        torch.zeros(2, dtype=torch.uint8),
    )
    spec = seg_mod.MegaV2Spec(8, 7168, 3072, 384, 6, "a8w4", 1024)
    with mock.patch.object(
        seg_mod, "_mega", lambda: types.SimpleNamespace(MegaMoEV2=ctor)
    ):
        need = seg_mod.instance_need(spec, weights, dry_device)
    assert need == MemoryNeed(device=120 + 7 + 24 * strided, symmetric=400 + 64)
    assert seen["fake"] == "FakeTensor" and seen["strided"] == weights.w1.stride()
    assert seen["rank"] == 0 and seen["max_tok_per_rank"] == 1024


@requires_mori
@pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx() != "gfx950",
    reason="the constructor's dry run as on gfx950",
)
def test_instance_need_of_the_constructor():
    device = torch.device("cuda", torch.cuda.current_device())
    both = seg_mod.MegaV2Spec(8, 7168, 3072, 384, 6, "a8w4", 1024, swiglu_limit=10.0)
    large = dataclasses.replace(both, small_m_mtprs=())
    small = dataclasses.replace(both, max_tok_per_rank=256)
    weights = _meta_weights(48)
    needs = {
        name: seg_mod.instance_need(spec, weights, device)
        for name, spec in (("both", both), ("large", large), ("small", small))
    }
    assert all(n.device > 0 and n.symmetric > 0 for n in needs.values())
    # The small-input runtimes add their own buffers to the large-input route's.
    assert needs["both"].symmetric >= needs["large"].symmetric
    assert needs["both"].total > needs["large"].total
    assert needs["both"].total > needs["small"].total
    w2 = weights.w2
    strided = torch.empty(
        (w2.shape[0], w2.shape[2], w2.shape[1]), dtype=w2.dtype, device="meta"
    ).transpose(1, 2)
    copy = seg_mod.instance_need(both, dataclasses.replace(weights, w2=strided), device)
    assert copy.symmetric == needs["both"].symmetric
    assert copy.device == needs["both"].device + w2.numel() * w2.element_size()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (Triton)")
@pytest.mark.parametrize("tokens", [0, 1, 70, 200])
def test_shared_route_matches_vllm(tokens):
    from aiter.moev2.routing import shared_route

    routed = 48
    g = torch.Generator().manual_seed(tokens)
    ids = torch.randint(0, 384, (tokens, 6), generator=g, dtype=torch.int32)
    if tokens:
        ids[0, 1] = -1
    weights = torch.rand(tokens, 6, generator=g, dtype=torch.float32).half()
    ids, weights = ids.cuda(), weights.cuda()
    sid = shared_route.shared_expert_id(3, routed)
    assert sid == 3 * 49 + 48
    got_w, got_ids = shared_route.append_shared_expert(
        weights, ids, shared_expert_id=sid, routed_per_rank=routed
    )
    want_ids = torch.cat(
        [
            torch.where(ids >= 0, ids + ids // routed, ids),
            torch.full((tokens, 1), sid, dtype=ids.dtype, device=ids.device),
        ],
        1,
    )
    want_w = torch.cat(
        [weights.float(), torch.ones(tokens, 1, device=weights.device)], 1
    )
    assert torch.equal(got_ids, want_ids) and torch.equal(got_w, want_w)
    assert got_w.dtype == torch.float32 and got_w.is_contiguous()


@pytest.mark.parametrize(
    "weights_shape, ids_shape, match",
    [
        ((1, 6), (2, 6), "one shape"),
        ((2, 5), (2, 6), "one shape"),
        ((12,), (12,), "one shape"),
        ((2, 6), (2, 6), "one CUDA device"),
    ],
)
def test_shared_route_refuses_mismatched_inputs(weights_shape, ids_shape, match):
    """Refused before any launch, so CPU tensors are enough."""
    from aiter.moev2.routing import shared_route

    with pytest.raises(ValueError, match=match):
        shared_route.append_shared_expert(
            torch.ones(weights_shape),
            torch.zeros(ids_shape, dtype=torch.int32),
            shared_expert_id=48,
            routed_per_rank=48,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_shared_route_refuses_inputs_on_two_devices():
    from aiter.moev2.routing import shared_route

    with pytest.raises(ValueError, match="one CUDA device"):
        shared_route.append_shared_expert(
            torch.ones(2, 6),
            torch.zeros(2, 6, dtype=torch.int32, device="cuda"),
            shared_expert_id=48,
            routed_per_rank=48,
        )


def test_path_registration():
    assert "mega_v2" in paths.ENTRIES
    registered = paths.registered()["mega_moe_v2"]
    assert registered is path.PATH and registered.entry == "mega_v2"
    assert not registered.graduated
    assert registered.dispatch_record is None and not registered.segments
