# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Path `mega_moe_gfx1250` against legacy `MegaMoEGfx1250.forward`, forward by forward.

On CPU, as gfx1250 (`arch_sim`): one pipeline whose transport (`_EpDispatcher`: its
dispatch stage, MORI or compact, and its combine, fused scatter or MORI) is a fake that
records every call, with legacy's grouped GEMM wrapper real and its TDM kernel entry
stubbed, and `get_2stage_cfgs` raising (legacy's fall-through). Each forward runs
through legacy and through v2: the same outcome (output, exception, fall-through), the
same transport calls and stream waits in the same order, the same kernel-entry
arguments and log lines, and v2 runs exactly the forwards whose nested call legacy's
grouped branch serves. Then the claims, the hook, the template and engines.
"""

import dataclasses
import inspect
from types import SimpleNamespace

import pytest
import torch
from mori_stand_in import install_mori_stand_in

install_mori_stand_in()

from moe_dispatch.arch_sim import simulated_arch
from moe_dispatch.differential import captured_logs, grouped_entry_kwargs, moev2_mode

import aiter.fused_moe as fm
from aiter import ActivationType, dtypes
from aiter.moev2 import engine as eng
from aiter.moev2 import paths
from aiter.moev2.engine import _canonical
from aiter.moev2.migration import mega_moe_gfx1250 as path
from aiter.moev2.problem import ParallelSpec
from aiter.moev2.segments.comm_gfx1250 import CommDispatchGfx1250, compact_geometry
from aiter.moev2.segments.grouped_gfx1250 import GROUPED_P2P
from aiter.ops.flydsl import grouped_moe_gfx1250 as grouped
from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import mega_moe as mm
from aiter.ops.flydsl.kernels.mega_moe_gfx1250 import s1f_ctl
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.recipe import ExpertComputeConfig
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages.base import (
    BatchLayout,
    ExpertGrouping,
    Routing,
    _check_recv_token_bound,
    _ComputeTarget,
    _DispatchBatch,
)
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages.dispatch_compact import (
    _CompactDispatch,
)
from aiter.ops.flydsl.kernels.mega_moe_gfx1250.types import Stage2ScatterContext

_ENV = (
    "AITER_USE_GROUPED_GEMM",
    "AITER_DISABLE_GROUPED_A8W4",
    "AITER_FORCE_GFX1250",
    "AITER_FORCE_A8W4",
    "AITER_SITUV2_A8W4",
    "AITER_SITUV2_A4W4",
    "GPU_ARCHS",
    "TARGET_ARCH",
    "AITER_GPU_ARCHS",
    "AITER_MOEV2",
)
WORLD, RANK, E, TOPK, MODEL, INTER, MAXT = 2, 1, 8, 2, 256, 128, 16
LOCAL = E // WORLD


class _FellThrough(Exception):
    """Legacy reached `get_2stage_cfgs`: the grouped branch returned None."""


class _Fusion:
    """The compact stage's stage-1 fusion (S1F): its verdict and end of step."""

    def __init__(self, log, eligible):
        self.log, self._eligible = log, eligible

    def eligible(self, bias1, bias2):
        self.log.append(("s1f.eligible", bias1, bias2))
        return self._eligible

    def gemm1(self, *args, **kwargs):  # the hook the grouped GEMM would call
        raise AssertionError("the TDM kernel entry is stubbed")

    def finish(self, s1f):
        self.log.append(("s1f.finish", s1f))


def _recv_x(config):
    spec = config.dispatch_wire_spec
    width = config.dispatch_token_nbytes // spec.recv_dtype.itemsize
    return torch.zeros(config.max_recv, width, dtype=spec.recv_dtype)


class _Compact(_CompactDispatch):
    """The compact dispatch's attributes `forward` reads (no arena, no kernels)."""

    def __init__(self, config, log, s1f):
        self.config, self.log = config, log
        self.fusion = _Fusion(log, s1f)
        self.recv_x = _recv_x(config)
        self.recv_scales = torch.zeros(
            config.max_recv, config.dispatch_scale_nbytes, dtype=torch.uint8
        )
        self._dummy_ids = torch.zeros(1, config.topk, dtype=torch.int32)
        self._dummy_wts = torch.zeros(1, config.topk, dtype=torch.float32)

    def prepare_step(self, recv_token_bound):
        _check_recv_token_bound(self.config, "recv_token_bound", recv_token_bound)
        self.log.append(("prepare_step", recv_token_bound))


class _Mori:
    def __init__(self, config):
        gen = torch.Generator().manual_seed(1)
        self.recv_x = _recv_x(config)
        self.recv_weights = torch.rand(config.max_recv, config.topk, generator=gen)
        self.recv_ids = torch.randint(
            0, E, (config.max_recv, config.topk), generator=gen, dtype=torch.int32
        )
        self.recv_scales = (
            torch.zeros(
                config.max_recv, config.dispatch_scale_nbytes, dtype=torch.uint8
            )
            if config.is_quant_dispatch_wire
            else None
        )


class _Stream:
    def __init__(self, log):
        self.log = log

    def wait_event(self, event):
        self.log.append(("wait_event", event))


class _Ep:
    """`_EpDispatcher` as `forward` uses it, recording each call."""

    def megakernel_for(self, recv_token_bound):
        # Differential tests exercise the staged path on both sides.
        return None

    def __init__(self, config, s1f=False):
        self.config = config
        self.log = []
        recipe = config.recipe
        self._combine = SimpleNamespace(
            scales_routed=recipe.combine == mm.CombineKind.FUSED_SCATTER
        )
        if recipe.dispatch == mm.DispatchKind.COMPACT:
            self._dispatch = _Compact(config, self.log, s1f)
        else:
            self._dispatch = _Mori(config)
        self.total_recv = torch.tensor([5], dtype=torch.int32)
        self._reverse = torch.arange(config.max_recv, dtype=torch.int32)
        self._stage = torch.zeros(config.max_recv, MODEL, dtype=torch.bfloat16)
        self._out = torch.zeros(MAXT, MODEL, dtype=torch.bfloat16)
        self._masked_m = torch.full((LOCAL,), 3, dtype=torch.int32)
        self._psum = torch.arange(LOCAL, dtype=torch.int32) * 16
        self._rowmap = torch.zeros(config.max_recv + 1, 2, dtype=torch.int32)

    @property
    def recv_scales(self):
        return self._dispatch.recv_scales

    def recv_views(self):
        d = self._dispatch
        return d.recv_x, d.recv_weights, d.recv_ids

    def dispatch(self, hidden_states, topk_weights, topk_ids, **step):
        compact = isinstance(self._dispatch, _CompactDispatch)
        allowed = {"recv_token_bound", "next_topk_ids", "next_recv_token_bound"}
        allowed |= {"begin_step", "s1f"} if compact else {"begin_step"}
        assert set(step) <= allowed, step
        bound = step.get("recv_token_bound")
        _check_recv_token_bound(self.config, "recv_token_bound", bound)
        _check_recv_token_bound(
            self.config, "next_recv_token_bound", step.get("next_recv_token_bound")
        )
        self.log.append(("dispatch", hidden_states, topk_weights, topk_ids, step))
        count = int(hidden_states.shape[0])
        routing = Routing(count, self._reverse[: count * TOPK])
        d = self._dispatch
        if compact:
            return _DispatchBatch(
                x=d.recv_x,
                topk_weights=d._dummy_wts,
                topk_ids=d._dummy_ids,
                scales=d.recv_scales,
                num_local_tokens=None,
                routing=routing,
                layout=BatchLayout.EXPERT_GROUPED,
                grouping=ExpertGrouping(
                    masked_m=self._masked_m,
                    psum=self._psum,
                    ep_rowmap=self._rowmap,
                    wire_row_stride=1024,
                    recv_bound=bound or self.config.max_recv,
                    align_m=16,
                    rows=64,
                    row_gather=not step.get("s1f", False),
                ),
            )
        x, weights, ids = self.recv_views()
        scales = d.recv_scales
        if bound is not None:
            x, weights, ids = x[:bound], weights[:bound], ids[:bound]
            scales = None if scales is None else scales[:bound]
        return _DispatchBatch(
            x=x,
            topk_weights=weights,
            topk_ids=ids,
            scales=scales,
            num_local_tokens=self.total_recv,
            routing=routing,
            layout=BatchLayout.TOKEN_MAJOR,
        )

    def prepare(self, batch, quant_bits):
        self.log.append(("prepare", batch.layout, quant_bits))
        if self.config.recipe.combine == mm.CombineKind.MORI:
            return _ComputeTarget(output=self._stage[: batch.x.shape[0]])
        grouped_rows = batch.layout is BatchLayout.EXPERT_GROUPED
        scatter = Stage2ScatterContext(
            arena_handle=1234,
            combine_input_offset=4096,
            slot_stride_bytes=self.config.combine_slot_stride_for(quant_bits),
            max_tokens_per_rank=self.config.max_tokens_per_rank,
            world_size=self.config.world_size,
            source_token_map=batch.routing.source_token_map,
            **(batch.grouping.scatter_fields() if grouped_rows else {}),
            combine_quant_bits=quant_bits,
            post_norm_combine=self.config.recipe.post_expert_norm,
        )
        return _ComputeTarget(
            scatter=scatter, dispatch_context=scatter if grouped_rows else None
        )

    def combine(self, routing, quant_bits, expert_out=None, **kw):
        staged = expert_out is not None and expert_out.data_ptr() == (
            self._stage.data_ptr()
        )
        self.log.append(("combine", routing, quant_bits, expert_out, staged, kw))
        out = self._out[: routing.token_count]
        out.fill_(len(self.log))
        if kw.get("shared_add") is not None:
            out += kw["shared_add"][: routing.token_count]
        return out


def _mega(recipe=None, s1f=False, situ=False):
    """A `MegaMoEGfx1250` as `from_recipe` builds it, on the fake transport."""
    recipe = recipe or mm.MegaMoERecipe(dispatch_wire="fp8")
    geometry = mm.MegaMoEGeometry(
        rank=RANK,
        world_size=WORLD,
        model_dim=MODEL,
        inter_dim=INTER,
        experts=E,
        topk=TOPK,
        max_tokens_per_rank=MAXT,
    )
    mega = mm.MegaMoEGfx1250.__new__(mm.MegaMoEGfx1250)
    mega.recipe, mega.geometry = recipe, geometry
    betas = {
        "float": (2.0, 3.0),
        "int": (2, 3),
        "tensor": (torch.tensor(2.0), torch.tensor(3.0)),
        "vector": (torch.full((LOCAL,), 2.0), torch.full((LOCAL,), 3.0)),
    }
    mega.situ_beta, mega.situ_linear_beta = betas.get(situ, (None, None))
    mega.expert_mask = torch.zeros(E, dtype=torch.int32)
    mega.expert_mask[RANK * LOCAL : (RANK + 1) * LOCAL] = 1
    mega._config = mm.MegaMoEConfig(recipe=recipe, geometry=geometry)
    mega._ep = _Ep(mega._config, s1f)
    return mega


def _fp4(*shape):
    return torch.zeros(*shape, dtype=torch.uint8).view(dtypes.fp4x2)


def _weights(dtype="fp4x2"):
    w = {
        "w1": _fp4(LOCAL, 2 * INTER, MODEL // 2),
        "w2": _fp4(LOCAL, MODEL, INTER // 2),
        "w1_scale": torch.full((LOCAL, 2 * INTER, MODEL // 32), 127, dtype=torch.uint8),
        "w2_scale": torch.full((LOCAL, MODEL, INTER // 32), 127, dtype=torch.uint8),
    }
    if dtype == "uint8":
        w["w1"], w["w2"] = w["w1"].view(torch.uint8), w["w2"].view(torch.uint8)
    return w


def _args(m=5, weights="fp4x2", **kw):
    """`forward`'s arguments, the tensor ones by name (strings below)."""
    gen = torch.Generator().manual_seed(m)
    args = {
        "hidden_states": torch.randn(m, MODEL, generator=gen).to(torch.bfloat16),
        "topk_weights": torch.rand(m, TOPK, generator=gen),
        "topk_ids": torch.randint(0, E, (m, TOPK), generator=gen, dtype=torch.int32),
        **_weights(weights),
    }
    tensors = {
        "bias1": torch.zeros(LOCAL, 2 * INTER),
        "bias2": torch.zeros(LOCAL, MODEL),
        "a1_scale": torch.full((m, MODEL // 32), 127, dtype=torch.uint8),
        "a2_scale": torch.full((1,), 1.0),
        "next_ids": torch.randint(0, E, (3, TOPK), generator=gen, dtype=torch.int32),
        "shared": torch.full((m, MODEL), 0.25, dtype=torch.bfloat16),
        "rms": torch.ones(MODEL, dtype=torch.bfloat16),
        "fp32 x": torch.randn(m, MODEL, generator=gen),
        "bad w1": _fp4(LOCAL, INTER, MODEL // 2),
        "event": "an event",
    }
    for name, value in kw.items():
        args[name] = tensors.get(value, value) if isinstance(value, str) else value
    return args


def _recipe(**kw):
    compute = kw.pop("compute", None)
    if compute is not None:
        kw["compute"] = ExpertComputeConfig(**compute)
    kw.setdefault("dispatch_wire", "fp8")
    return mm.MegaMoERecipe(**kw)


# name: (recipe, pipeline, forward arguments, environment, served by legacy's grouped
# branch: True, or None (raises before or after it). Within a recipe's constraints the
# branch serves every call on gfx1250 (the decline is tested on its own).
CASES = {
    "mori fp8": ({}, {}, {}, {}, True),
    "mori fp4": ({"dispatch_wire": "fp4"}, {}, {}, {}, True),
    "mori bf16": ({"dispatch_wire": "bf16"}, {}, {}, {}, True),
    "mori bf16, AITER_FORCE_A8W4": (
        {"dispatch_wire": "bf16"},
        {},
        {},
        {"AITER_FORCE_A8W4": "1"},
        True,
    ),
    "mori bf16, a1_scale": (
        {"dispatch_wire": "bf16"},
        {},
        {"a1_scale": "a1_scale"},
        {},
        True,
    ),
    "mori, bound": ({}, {}, {"recv_token_bound": 8}, {}, True),
    "mori, bound 0": ({}, {}, {"recv_token_bound": 0}, {}, None),
    "mori, bound past the arena": ({}, {}, {"recv_token_bound": 999}, {}, None),
    "mori, next ids": (
        {},
        {},
        {"next_topk_ids": "next_ids", "next_recv_token_bound": 4},
        {},
        True,
    ),
    "combine_wire fp8": (
        {"combine_wires": ("bf16", "fp8")},
        {},
        {"combine_wire": "fp8"},
        {},
        True,
    ),
    "combine_wire bf16 of an fp8 build": (
        {"combine_wires": ("bf16", "fp8")},
        {},
        {"combine_wire": "bf16"},
        {},
        True,
    ),
    "combine_quant mxfp8": (
        {"combine_wires": ("bf16", "fp8")},
        {},
        {"combine_quant": "mxfp8"},
        {},
        True,
    ),
    "combine_wire not built": ({}, {}, {"combine_wire": "fp8"}, {}, None),
    "combine_wire and combine_quant": (
        {"combine_wires": ("bf16", "fp8")},
        {},
        {"combine_wire": "fp8", "combine_quant": "mxfp8"},
        {},
        None,
    ),
    "combine_wire unknown": ({}, {}, {"combine_wire": "fp6"}, {}, None),
    "combine_quant unknown": ({}, {}, {"combine_quant": "int8"}, {}, None),
    "mori combine": ({"combine": "mori"}, {}, {}, {}, True),
    "mori combine, bound": ({"combine": "mori"}, {}, {"recv_token_bound": 8}, {}, True),
    "compact fp8": ({"dispatch": "compact"}, {}, {}, {}, True),
    "compact fp4": ({"dispatch": "compact", "dispatch_wire": "fp4"}, {}, {}, {}, True),
    "compact, bound and next ids": (
        {"dispatch": "compact"},
        {},
        {
            "recv_token_bound": 8,
            "next_topk_ids": "next_ids",
            "next_recv_token_bound": 8,
        },
        {},
        True,
    ),
    "compact, S1F drops the next ids": (
        {"dispatch": "compact"},
        {"s1f": True},
        {"next_topk_ids": "next_ids"},
        {},
        True,
    ),
    "compact, S1F, bias": (
        {"dispatch": "compact"},
        {"s1f": True},
        {"bias1": "bias1", "bias2": "bias2"},
        {},
        True,
    ),
    "compact, bound 0": (
        {"dispatch": "compact"},
        {},
        {"recv_token_bound": 0},
        {},
        None,
    ),
    "swiglu, limit": (
        {"compute": {"activation": ActivationType.Swiglu, "swiglu_limit": 7.0}},
        {},
        {},
        {},
        True,
    ),
    "situv2": (
        {"compute": {"activation": ActivationType.Situv2}},
        {"situ": "float"},
        {},
        {},
        True,
    ),
    "situv2 default betas": (
        {"compute": {"activation": ActivationType.Situv2}},
        {},
        {},
        {},
        True,
    ),
    # The nested `fused_moe_` op converts float arguments, or raises.
    "situv2, int betas": (
        {"compute": {"activation": ActivationType.Situv2}},
        {"situ": "int"},
        {},
        {},
        True,
    ),
    "situv2, tensor betas": (
        {"compute": {"activation": ActivationType.Situv2}},
        {"situ": "tensor"},
        {},
        {},
        True,
    ),
    "situv2, vector betas": (
        {"compute": {"activation": ActivationType.Situv2}},
        {"situ": "vector"},
        {},
        {},
        None,
    ),
    "silu ignores the betas": ({}, {"situ": "vector"}, {}, {}, True),
    "eps tensor": ({}, {}, {"post_gemm2_rms_eps": torch.tensor(1e-5)}, {}, True),
    "eps vector": ({}, {}, {"post_gemm2_rms_eps": torch.ones(2)}, {}, None),
    "pads": (
        {"compute": {"hidden_pad": 64, "intermediate_pad": 32}},
        {},
        {},
        {},
        True,
    ),
    "bias": ({}, {}, {"bias1": "bias1", "bias2": "bias2"}, {}, True),
    "a2_scale": ({}, {}, {"a2_scale": "a2_scale"}, {}, True),
    "a1_scale on a quantizing wire": ({}, {}, {"a1_scale": "a1_scale"}, {}, None),
    "uint8 weights": ({}, {}, {"weights": "uint8"}, {}, True),
    "shared_add, shared_ready": (
        {},
        {},
        {"shared_add": "shared", "shared_ready": "event"},
        {},
        True,
    ),
    "post norm": (
        {"post_expert_norm": True},
        {},
        {"post_gemm2_rms_weight": "rms", "post_gemm2_rms_eps": 1e-5},
        {},
        True,
    ),
    "post norm, compact": (
        {"post_expert_norm": True, "dispatch": "compact"},
        {},
        {"post_gemm2_rms_weight": "rms"},
        {},
        True,
    ),
    "post norm missing": ({"post_expert_norm": True}, {}, {}, {}, None),
    "post norm without the recipe's": (
        {},
        {},
        {"post_gemm2_rms_weight": "rms"},
        {},
        None,
    ),
    "post norm eps 0": (
        {"post_expert_norm": True},
        {},
        {"post_gemm2_rms_weight": "rms", "post_gemm2_rms_eps": 0.0},
        {},
        None,
    ),
    "zero tokens": ({}, {}, {"m": 0}, {}, True),
    "zero tokens, compact": ({"dispatch": "compact"}, {}, {"m": 0}, {}, True),
    "max tokens": ({}, {}, {"m": MAXT}, {}, True),
    "too many tokens": ({}, {}, {"m": MAXT + 1}, {}, None),
    "fp32 hidden_states": ({}, {}, {"hidden_states": "fp32 x"}, {}, None),
    "wrong w1 shape": ({}, {}, {"w1": "bad w1"}, {}, None),
    "no w2_scale": ({}, {}, {"w2_scale": None}, {}, None),
    "grouped disabled": ({}, {}, {}, {"AITER_DISABLE_GROUPED_A8W4": "1"}, None),
}


@pytest.fixture
def h(monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    rec = {"tdm": [], "served": [], "launches": 0, "stream": None}

    def tdm(*args, **kwargs):
        rec["tdm"].append((args, grouped_entry_kwargs(kwargs)))
        out = kwargs.get("output")
        if out is None:
            return torch.full(
                (args[0].shape[0], kwargs["model_dim"]), 0.5, dtype=kwargs["dtype"]
            )
        return out.fill_(0.5)

    def two_stage(*args, **kwargs):
        raise _FellThrough

    real = grouped.grouped_gemm_gfx1250_a8w4

    def grouped_entry(*args, **kwargs):
        out = real(*args, **kwargs)
        rec["served"].append(out is not None)
        return out

    real_launch = GROUPED_P2P.launch

    def launch(*args, **kwargs):
        rec["launches"] += 1
        return real_launch(*args, **kwargs)

    monkeypatch.setattr(grouped, "_grouped_a8w4_tdm_moe", tdm)
    monkeypatch.setattr(grouped, "grouped_gemm_gfx1250_a8w4", grouped_entry)
    monkeypatch.setattr(fm, "get_2stage_cfgs", two_stage)
    monkeypatch.setattr(GROUPED_P2P, "launch", launch)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: rec["stream"])
    grouped._find_grouped_config.cache_clear()
    with captured_logs():
        grouped._load_grouped_config_rows()  # logs the table merge on first use
    return rec


def _same(a, b):
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return (
            isinstance(a, torch.Tensor)
            and isinstance(b, torch.Tensor)
            and a.shape == b.shape
            and a.dtype == b.dtype
            and a.stride() == b.stride()
            and torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        )
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        return type(a) is type(b) and all(
            _same(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a)
        )
    if isinstance(a, (tuple, list)):
        return (
            isinstance(b, (tuple, list))
            and len(a) == len(b)
            and all(_same(x, y) for x, y in zip(a, b))
        )
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(_same(a[k], b[k]) for k in a)
        )
    return type(a) is type(b) and a == b


def _outcome(h, mega, args):
    """The outcome, transport calls and stream waits, kernel-entry calls, grouped
    results, v2 launches and log lines of one forward."""
    mega._ep.log.clear()
    h["tdm"].clear()
    h["served"].clear()
    h["launches"] = 0
    h["stream"] = _Stream(mega._ep.log)
    # The tile lookup logs its miss once per shape (lru_cache): start each run cold.
    grouped._find_grouped_config.cache_clear()
    with captured_logs() as logs:
        try:
            out = mega.forward(
                args["hidden_states"],
                args["topk_weights"],
                args["topk_ids"],
                **{
                    k: v
                    for k, v in args.items()
                    if k not in ("hidden_states", "topk_weights", "topk_ids")
                },
            )
            result = ("out", out.clone(), out.data_ptr() == mega._ep._out.data_ptr())
        except _FellThrough:
            result = ("fell through",)
        except Exception as e:  # noqa: BLE001
            result = ("raised", type(e).__name__, str(e))
    return (
        result,
        list(mega._ep.log),
        list(h["tdm"]),
        list(h["served"]),
        h["launches"],
        list(logs),
    )


def _case(name):
    recipe, pipeline, kw, env, served = CASES[name]
    return _mega(_recipe(**recipe), **pipeline), _args(**kw), env, served


@pytest.mark.parametrize("name", CASES)
def test_forward_matches_legacy(h, monkeypatch, name):
    mega, args, env, served = _case(name)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with simulated_arch("gfx1250"):
        legacy = _outcome(h, mega, args)
        with moev2_mode(path.NAME):
            v2 = _outcome(h, mega, args)
    result, log, tdm, legacy_served, legacy_launches, logs = legacy
    assert legacy_launches == 0
    if served is None:
        assert result[0] == "raised", result
    else:
        assert legacy_served == [served], (legacy_served, result)
        assert result[0] == "out", result
    assert _same(v2[0], result), (v2[0], result)
    assert _same(v2[1], log), (v2[1], log)
    assert _same(v2[2], tdm), "kernel-entry arguments differ"
    assert v2[3] == legacy_served
    assert v2[5] == logs
    assert v2[4] == int(legacy_served == [True])


@pytest.mark.parametrize(
    "name,reduce_scale",
    [
        ("shared_add, shared_ready", 2.0),
        ("compact fp4", 2.0),
        ("combine_wire fp8", 1.0),
        ("mori combine", 1.0),
        ("post norm", 1.0),
    ],
)
def test_routed_scale_applied_once(h, name, reduce_scale):
    mega, args, _, _ = _case(name)
    args["routed_scale"] = 2.0
    original = args["topk_weights"].clone()
    with simulated_arch("gfx1250"):
        for mode in ("off", path.NAME):
            with moev2_mode(mode):
                result, log, _, _, launches, _ = _outcome(h, mega, args)
            assert result[0] == "out", result
            assert launches == int(mode == path.NAME)
            weights = next(e[2] for e in log if e[0] == "dispatch")
            kw = next(e[-1] for e in log if e[0] == "combine")
            assert kw["routed_scale"] == reduce_scale
            assert torch.equal(weights * reduce_scale, original * 2)
            assert torch.equal(args["topk_weights"], original)
            assert kw["shared_add"] is args.get("shared_add")
            if kw["post_norm"] is not None:
                assert kw["post_norm"][2] is weights


def test_forward_consumes_a_registered_presort_as_legacy(h):
    """Legacy's nested fused_moe pops a registered presort (unread): v2 does too."""
    mega, args, _, _ = _case("mori fp8")
    with simulated_arch("gfx1250"):
        for mode in ("off", path.NAME):
            with moev2_mode(mode):
                fm.register_presorted_moe({"M": args["topk_ids"].shape[0]})
                try:
                    outcome = _outcome(h, mega, args)
                finally:
                    left = fm.pop_presorted_moe()
            assert outcome[0][0] == "out", (mode, outcome[0])
            assert outcome[4] == int(mode == path.NAME)
            assert left is None, mode


def test_off_gfx1250_stays_legacy(h):
    mega, args, _, _ = _case("mori fp8")
    with simulated_arch("gfx950"), moev2_mode(path.NAME):
        assert not path.claims({"mega": mega, **_hook_call(args)})
        assert _outcome(h, mega, args)[4] == 0


def _hook_call(args):
    params = inspect.signature(mm.MegaMoEGfx1250.forward).parameters
    call = {k: p.default for k, p in params.items() if k != "self"}
    call.update(args)
    return call


def _claims(name):
    mega, args, _, _ = _case(name)
    return path.claims({"mega": mega, **_hook_call(args)})


def test_claims(h, monkeypatch):
    with simulated_arch("gfx1250"):
        assert _claims("mori fp8") and _claims("compact fp4")
        mega, args, _, _ = _case("compact fp4")
        assert not path.claims(
            {"mega": mega, **_hook_call(args), "shared_experts": object()}
        )
        assert _claims("situv2") and _claims("silu ignores the betas")
        assert _claims("situv2, tensor betas")
        assert not _claims("situv2, vector betas") and not _claims("eps vector")
        assert not _claims("no w2_scale")
        assert not _claims("wrong w1 shape")
        monkeypatch.setenv("AITER_DISABLE_GROUPED_A8W4", "1")
        assert not _claims("mori fp8")


def test_a_call_the_grouped_branch_would_not_serve(h, monkeypatch):
    """Legacy falls through to the 2-stage dispatch, which ignores the scatter: the path
    does not claim it, and its forward refuses it before the dispatch."""
    seen = []

    def unsupported(c, q):
        seen.append(q)
        return "a reason"

    monkeypatch.setattr(GROUPED_P2P, "unsupported", unsupported)
    with simulated_arch("gfx1250"):
        assert not _claims("mori fp8")
        assert seen == [dtypes.fp8]
        mega, args, _, _ = _case("compact fp4")
        dispatch = CommDispatchGfx1250.adopt(mega)
        combine = path.CommCombineGfx1250(dispatch)
        with pytest.raises(NotImplementedError, match="a reason"):
            path.forward(dispatch, combine, _hook_call(args))
        assert mega._ep.log == []


def test_hook_passes_every_forward_argument(h, monkeypatch):
    mega, args, _, _ = _case("mori fp8")
    seen = []
    monkeypatch.setattr(
        path, "forward", lambda d, c, call, **kw: seen.append(call) or "out"
    )
    with simulated_arch("gfx1250"), moev2_mode(path.NAME):
        out = mega.forward(
            args["hidden_states"],
            args["topk_weights"],
            args["topk_ids"],
            **{k: args[k] for k in ("w1", "w2", "w1_scale", "w2_scale")},
            recv_token_bound=8,
        )
    assert out == "out"
    expected = _hook_call(args) | {"recv_token_bound": 8}
    assert seen[0]["mega"] is mega
    passed = {k: v for k, v in seen[0].items() if not k.startswith(("mega", "_"))}
    assert _same(passed, expected)


class _Group:
    """A `GroupCoordinator` as the engine reads it."""

    rank_in_group, world_size, cpu_group, device = RANK, WORLD, None, None


def _gather(gathered, record, group=None):
    gathered[:] = [record] * len(gathered)


def _template(recipe=None, **kw):
    fields = {
        "communicator": "cco",
        "recipe": recipe or _recipe(),
        "world_size": WORLD,
        "model_dim": MODEL,
        "inter_dim": INTER,
        "experts": E,
        "topk": TOPK,
        "max_tokens_per_rank": MAXT,
    }
    return path.MegaMoEGfx1250Template(**{**fields, **kw})


def _engine(template, monkeypatch, capture=0, s1f=False, max_tokens=MAXT):
    built = []

    def from_recipe(recipe, geometry, *, communicator, situ_beta, situ_linear_beta):
        assert communicator == "cco" and geometry.rank == RANK
        mega = _mega(recipe, s1f=s1f)
        assert mega.geometry == geometry
        built.append(mega)
        return mega

    monkeypatch.setattr(mm.MegaMoEGfx1250, "from_recipe", staticmethod(from_recipe))
    monkeypatch.setattr(
        mm.MegaMoEGfx1250, "required_vmm_bytes", staticmethod(lambda r, g: 1 << 20)
    )
    monkeypatch.setattr("torch.distributed.all_gather_object", _gather)
    parallel = ParallelSpec("ep", WORLD, "a2a", "cco", MAXT, LOCAL)
    engine = eng.MoeEngine.create(
        template,
        max_tokens=max_tokens,
        parallel=parallel,
        comm=_Group(),
        capture_max_tokens=capture,
    )
    engine.prepare()
    assert len(built) == 1
    return engine, built[0]


ENGINE_CASES = {
    "mori fp8": ({}, {}, {}),
    "bound and combine wire": (
        {"combine_wires": ("bf16", "fp8")},
        {"combine_wire": {8: "fp8"}, "recv_token_bound": {8: 16}},
        {},
    ),
    "compact": ({"dispatch": "compact"}, {}, {"next_topk_ids": "next_ids"}),
    "post norm": (
        {"post_expert_norm": True},
        {"side_inputs": {"post_gemm2_rms_weight"}, "post_gemm2_rms_eps": 1e-5},
        {},
    ),
}


@pytest.mark.parametrize("name", ENGINE_CASES)
def test_engine_matches_legacy(h, monkeypatch, name):
    recipe, kw, hints = ENGINE_CASES[name]
    template = _template(_recipe(**recipe), **kw)
    with simulated_arch("gfx1250"):
        engine, mega = _engine(template, monkeypatch)
        m = 6
        args = _args(m=m, shared_add="shared")
        side = {"shared_add": args["shared_add"]}
        if "post_gemm2_rms_weight" in template.side_inputs:
            side["post_gemm2_rms_weight"] = torch.ones(MODEL, dtype=torch.bfloat16)
        hint_values = {k: _args(m=m, **{k: v})[k] for k, v in hints.items()}
        weights = eng.MoeWeights(
            args["w1"], args["w2"], args["w1_scale"], args["w2_scale"]
        )
        mega._ep.log.clear()
        h["stream"] = _Stream(mega._ep.log)
        out = engine.forward(
            args["hidden_states"],
            args["topk_ids"],
            args["topk_weights"],
            weights=weights,
            step=eng.StepInfo(max_tokens_across_ranks=m),
            side_inputs=side,
            hints=hint_values,
        ).clone()
        v2_log, v2_tdm = list(mega._ep.log), list(h["tdm"])
        bucket = eng.bucket_of(m)
        legacy_args = {
            **args,
            **side,
            "recv_token_bound": template._recv_bound(bucket),
            "next_recv_token_bound": template._recv_bound(bucket),
            "combine_wire": template._combine_wire(bucket),
            "post_gemm2_rms_eps": template.post_gemm2_rms_eps,
            **hint_values,
        }
        legacy = _outcome(h, mega, legacy_args)
    assert legacy[0][0] == "out" and legacy[3] == [True]
    assert _same(out, legacy[0][1])
    assert _same(v2_log, legacy[1])
    assert _same(v2_tdm, legacy[2])


def test_engine_raises_for_a_forward_the_grouped_branch_does_not_serve(h, monkeypatch):
    template = _template()
    monkeypatch.setattr(GROUPED_P2P, "unsupported", lambda c, q: "a reason")
    with simulated_arch("gfx1250"):
        engine, mega = _engine(template, monkeypatch)
        args = _args(m=4)
        with pytest.raises(NotImplementedError, match="does not serve"):
            engine.forward(
                args["hidden_states"],
                args["topk_ids"],
                args["topk_weights"],
                weights=eng.MoeWeights(
                    args["w1"], args["w2"], args["w1_scale"], args["w2_scale"]
                ),
                step=eng.StepInfo(max_tokens_across_ranks=4),
            )
    assert mega._ep.log == []


def test_engine_refuses_counts_above_the_pipeline_capacity(h, monkeypatch):
    # An engine larger than the pipeline: an agreed count above max_tokens_per_rank is
    # refused on every rank (each has it), even one whose own rows fit, before dispatch.
    template = _template()
    with simulated_arch("gfx1250"):
        engine, mega = _engine(template, monkeypatch, max_tokens=2 * MAXT)
        assert engine.supports(MAXT) and not engine.supports(MAXT + 1)
        assert not engine.supports(2 * MAXT)
        args = _args(m=4)
        with pytest.raises(ValueError, match=f"does not serve {2 * MAXT} tokens"):
            engine.forward(
                args["hidden_states"],
                args["topk_ids"],
                args["topk_weights"],
                weights=eng.MoeWeights(
                    args["w1"], args["w2"], args["w1_scale"], args["w2_scale"]
                ),
                step=eng.StepInfo(max_tokens_across_ranks=2 * MAXT),
            )
    assert mega._ep.log == []


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("bound", [None, 16])
def test_engine_capture_warms_the_compact_plans(h, monkeypatch, bound, enabled):
    monkeypatch.setenv("AITER_MEGAKERNEL", "1" if enabled else "0")
    bounds = {} if bound is None else {b: bound for b in eng.buckets(MAXT)}
    template = _template(_recipe(dispatch="compact"), recv_token_bound=bounds)
    with simulated_arch("gfx1250"):
        engine, mega = _engine(template, monkeypatch, capture=4)
        warmed = []
        monkeypatch.setattr(
            mega._ep, "warmup", lambda b, t, **kw: warmed.append((b, t)), raising=False
        )
        engine.capture()
    captured = sorted(engine.captured)
    if bound is None and not enabled:
        assert warmed == [(None, t) for t in range(1, max(captured) + 1)]
    elif bound is None:
        # Unbound buckets warm the busiest rank's bound: world x the largest count.
        assert sorted(warmed) == sorted(
            (template.world_size * min(eng.bucket_range(b)[1] or MAXT, MAXT), None)
            for b in captured
        )
    else:
        assert warmed == [(bound, None)] * len(captured)


def test_template_plans(h, monkeypatch):
    monkeypatch.setattr(path, "get_gfx_runtime", lambda: "gfx1250")
    template = _template(
        _recipe(combine_wires=("bf16", "fp8")),
        combine_wire={8: "fp8"},
        recv_token_bound={8: 16},
    )
    plan = template.resolve(8, graph_capture=False)
    assert plan.description == (
        "comm.dispatch_gfx1250(dispatch=mori, dispatch_wire=fp8, layout=token_major)"
        " | grouped_gfx1250(combine=fused_scatter, combine_wire=fp8, "
        "recv_token_bound=16) | comm.combine_gfx1250(combine=fused_scatter, "
        "combine_wire=fp8)  [] (source=default)"
    ), plan.description
    assert plan.identity == template.resolve(8, graph_capture=False).identity
    assert plan.identity != template.resolve(16, graph_capture=False).identity
    assert plan.output_lifetime == "until_next_forward"
    assert plan.hints == {"next_topk_ids"}
    assert plan.optional_side_inputs == {"shared_add"}
    assert plan.warmup is None
    compact = _template(_recipe(dispatch="compact"))
    assert compact.resolve(4, graph_capture=True).warmup is not None
    assert compact.resolve(4, graph_capture=False).warmup is None
    assert _template().resolve(4, graph_capture=True).warmup is None
    assert "layout=expert_grouped" in compact.resolve(4, False).description
    mori = _template(_recipe(combine="mori"))
    assert "combine=mori" in mori.resolve(4, False).description


def test_plans_agree_on_the_compact_geometry(h, monkeypatch):
    """Each rank resolves its compact dispatch's step from its tuning rows and
    `AITER_TDM_*`, and whether it runs the stage-1 kernel from its own environment: the
    plans carry both, so ranks that differ disagree before any allocates."""
    monkeypatch.setattr(path, "get_gfx_runtime", lambda: "gfx1250")
    compact = _template(_recipe(dispatch="compact"), recv_token_bound={8: 16})
    plan = compact.resolve(8, False)
    geometry = compact_geometry(compact.spec(), 16)
    align = geometry["step"]["align_m"]
    assert align > 0 and geometry["capacity"]["cap"] > 0
    assert f"compact: {_canonical(geometry)}" in plan.identity
    tile = 16 if align != 16 else 32
    monkeypatch.setenv("AITER_TDM_TILE_M", str(tile))
    assert compact_geometry(compact.spec(), 16)["step"]["align_m"] == tile
    assert compact.resolve(8, False).identity != plan.identity
    monkeypatch.delenv("AITER_TDM_TILE_M")
    assert geometry["stage1"] is None  # the shape gate refuses these sizes
    monkeypatch.setattr(s1f_ctl, "allocates_flags", lambda config: True)
    stage1 = compact.resolve(8, False).identity
    assert compact_geometry(compact.spec(), 16)["stage1"]["requant_disabled"] is False
    monkeypatch.setenv("AITER_S1F_MAX_RECV", "1")
    assert compact_geometry(compact.spec(), 16)["stage1"]["max_recv"] == 1
    assert len({plan.identity, stage1, compact.resolve(8, False).identity}) == 3
    assert compact_geometry(_template().spec(), 16) is None


def test_template_digests_the_grouped_tuning_table(tmp_path, monkeypatch):
    table = tmp_path / "grouped.csv"
    table.write_text("token\n1\n")
    monkeypatch.setenv("AITER_CONFIG_GROUPED_FMOE", str(table))
    first = _template().digests()
    assert first == {"grouped_fmoe_tuned": [eng.file_digest(table)]}
    table.write_text("token\n2\n")
    assert _template().digests() != first


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"combine_wire": "fp8"}, "not in the recipe's combine_wires"),
        ({"side_inputs": {"bias1"}}, "not per-call inputs"),
        ({"side_inputs": {"post_gemm2_rms_weight"}}, "post_expert_norm"),
        ({"max_tokens_per_rank": 0}, "max_tokens_per_rank"),
        ({"situ_beta": torch.tensor(2.0)}, "situ_beta must be a number"),
    ],
)
def test_template_refuses(kw, match):
    with pytest.raises(ValueError, match=match):
        _template(**kw)


def test_template_refuses_a_device_off_gfx1250(monkeypatch):
    monkeypatch.setattr(path, "get_gfx_runtime", lambda: "gfx950")
    template = _template()
    with pytest.raises(NotImplementedError, match="gfx1250; this device is gfx950"):
        template.resolve(4, False)
    assert template._dispatch is None


def test_prepare_checks_the_group(h, monkeypatch):
    template = dataclasses.replace(_template(), world_size=4)
    with simulated_arch("gfx1250"), pytest.raises(Exception, match="4 ranks"):
        _engine(template, monkeypatch)


class _Pipeline:
    def __init__(self, log):
        self.log = log

    def close(self):
        self.log.append(("close", self))


def test_dispatch_segment_lifecycle(monkeypatch):
    log = []

    def from_recipe(recipe, geometry, **kw):
        log.append(("build", geometry.rank))
        return _Pipeline(log)

    monkeypatch.setattr(mm.MegaMoEGfx1250, "from_recipe", staticmethod(from_recipe))
    ctx = eng.EngineContext(_Group(), RANK, WORLD, None, None)
    segment = CommDispatchGfx1250.for_spec(_template().spec())
    segment.prepare(ctx)
    built = segment.mega
    segment.release()
    assert log == [("build", RANK), ("close", built)] and segment.mega is None
    segment.prepare(ctx)  # an engine prepared after a release builds it again
    segment.abort()  # the close may be collective: dropped, not closed
    assert segment.mega is None and log[2:] == [("build", RANK)]
    adopted = _Pipeline(log)
    segment = CommDispatchGfx1250.adopt(adopted)
    segment.abort()
    segment.release()
    assert segment.mega is adopted and log[-1] == ("close", adopted)


def test_a_prepared_pipeline_serves_only_its_rank_of_its_group(monkeypatch):
    """An engine dropped without a release leaves its instance to the template's next
    engine."""
    built = []

    def from_recipe(recipe, geometry, **kw):
        built.append(_Pipeline([]))
        return built[-1]

    monkeypatch.setattr(mm.MegaMoEGfx1250, "from_recipe", staticmethod(from_recipe))
    current = [0]
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[0])
    segment = CommDispatchGfx1250.for_spec(_template().spec())
    segment.prepare(eng.EngineContext(_Group(), RANK, WORLD, None, None))
    with pytest.raises(ValueError, match=f"for {WORLD} ranks; the group has 4"):
        segment.check_context(eng.EngineContext(_Group(), RANK, 4, None, None))
    other = (RANK + 1) % WORLD
    with pytest.raises(
        ValueError, match=f"rank {RANK}'s on cuda:0; this rank is {other} "
    ):
        segment.check_context(eng.EngineContext(_Group(), other, WORLD, None, None))
    current[0] = 4
    with pytest.raises(
        ValueError, match=f"this rank is {RANK} in the group, on cuda:4"
    ):
        segment.check_context(eng.EngineContext(_Group(), RANK, WORLD, None, None))
    current[0] = 0
    segment.check_context(eng.EngineContext(_Group(), RANK, WORLD, None, None))
    segment.prepare(eng.EngineContext(_Group(), RANK, WORLD, None, None))
    assert len(built) == 1 and segment.mega is built[0]


def test_path_registration(monkeypatch):
    monkeypatch.delenv("AITER_MOEV2", raising=False)
    assert path.PATH.entry == "mega_gfx1250"
    assert path.NAME in paths.PLANNED
    assert not paths.any_active("mega_gfx1250")
    with moev2_mode(path.NAME):
        assert paths.any_active("mega_gfx1250")
