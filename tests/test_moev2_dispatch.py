# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""aiter.moev2 dispatch pieces on the CPU.

Per-key equality with the legacy code over the whole snapshot runs in a subprocess
(tests/moe_dispatch/key_checks.py, differential.py); the rest are unit tests.

NOTE: part of the aiter.moev2 migration (under active development, not graduated).
Please coordinate changes with the moev2 owners (@qli88). See aiter/moev2/README.md.

Golden snapshots: after an intended change to legacy MoE dispatch, run
`python tests/moe_dispatch/snapshot.py --update` and paste the changes it prints into
the PR.
"""

import collections
import dataclasses
import functools
import importlib
import inspect
import itertools
import logging
import math
import pathlib
import subprocess
import sys
import types

import pytest
import torch

import aiter.fused_moe as legacy
from aiter import ActivationType, QuantType, dtypes
from aiter.moev2 import api
from aiter.moev2.dispatch import (
    buf,
    call_cache,
    kernel_names,
    ops,
    overrides,
    plan,
    resolver,
    tuned,
    tuned_table,
)
from aiter.moev2.problem import (
    FEATURES,
    ActSpec,
    CallFacts,
    FrozenMap,
    MoeProblem,
    ScaleSpec,
    Shape,
    WeightLayout,
    scale_spec,
)
from aiter.moev2.segments.base import Cap, Params, Segment, UntunedFallback
from aiter.ops.flydsl.moe_common import (
    DEFAULT_SITUV2_BETA,
    DEFAULT_SITUV2_LINEAR_BETA,
    GateMode,
)
from aiter.presorted_moe import register_presorted_moe

_HERE = pathlib.Path(__file__).resolve().parent
_REPO = _HERE.parent
sys.path.insert(0, str(_HERE))


def _subprocess_check(script):
    proc = subprocess.run(
        [sys.executable, str(_HERE / "moe_dispatch" / script), "--check"],
        cwd=_REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout[-6000:] + proc.stderr[-3000:]


@pytest.fixture(autouse=True)
def _gfx950(request):
    """Dispatch reads the arch, CU count and the arch's fp8; simulate an MI355."""
    from moe_dispatch import arch_sim

    if "live_chip_info" in request.fixturenames:
        yield  # that fixture's test is about the real chip-info helpers
        return
    with arch_sim.simulated_arch("gfx950"):
        yield


@pytest.fixture
def live_chip_info():
    """The real chip-info module, out of the arch simulation, with its caches reset.

    `simulated_arch` replaces `get_gfx` and `get_gfx_runtime` with plain functions, so a
    test about which of the two dispatch calls cannot run inside it.
    """
    from aiter.jit.utils import chip_info

    def clear():
        # A test may have replaced one of these; whatever stands in needs no clearing.
        for name in ("get_gfx", "get_gfx_custom_op_core"):
            cache_clear = getattr(getattr(chip_info, name), "cache_clear", None)
            if cache_clear is not None:
                cache_clear()

    clear()
    try:
        yield chip_info
    finally:
        clear()


def test_problems_and_tuned_lookup_match_legacy_for_every_key():
    _subprocess_check("key_checks.py")


@pytest.mark.parametrize(
    "q_dtype,quant",
    [
        ("fp8", QuantType.per_Tensor),
        ("bf16", QuantType.No),
        ("fp8", QuantType.per_Token),
        ("fp8", QuantType.per_1x128),
    ],
)
def test_feature_variants_are_legacy_calls_with_one_change(q_dtype, quant):
    from moe_dispatch import keys

    q_dtype = getattr(dtypes, q_dtype)
    combo = (ActivationType.Silu, dtypes.bf16, q_dtype, q_dtype)
    combo += (quant, True, False, (0, 0))
    base = keys._make_key("grid", "base", (64, 7168, 256, 256, 8), combo)
    variants = keys.feature_keys([base], dtypes.fp8)
    assert [k.variant for k in variants] == list(keys._feature_variants(dtypes.fp8))
    signature = inspect.signature(legacy.get_2stage_cfgs.__wrapped__)
    for key in variants:
        signature.bind(*key.args, **key.call_kwargs())
        assert key.args != base.args or key.kwargs != base.kwargs, key.variant
    assert len({k.label() for k in variants}) == len(variants)


def _key(token=64, quant=QuantType.per_Tensor, fp8=None, w=None, **kwargs):
    fp8 = dtypes.fp8 if fp8 is None else fp8
    w = fp8 if w is None else w
    args = (token, 7168, 256, 256, 8, dtypes.bf16, fp8, w, quant, True)
    args += (ActivationType.Silu, False, 0, 0)
    return args, kwargs


def _problem(arch="gfx950", cu_num=256, **kwargs):
    args, kw = _key(**kwargs)
    return MoeProblem.from_legacy_key(*args, **kw, arch=arch, cu_num=cu_num)


# 2.1 problem


def test_problem_round_trips_through_the_legacy_key():
    for kwargs in (
        {},
        {"is_ep": True, "has_activation_scales": True},
        {"has_activation_scales": True, "_has_input_activation_scales": True},
        {"_exclude_mxmoe": True},
        {"_exclude_flydsl_blockscale": True},
        {"is_shuffled": False},
        {"is_shuffled": True, "opus_weights_shuffled": False},
        {"config_file": "/tmp/t.csv", "_disable_inline_sort": True},
        {"q_dtype_a2": dtypes.fp8, "input_dtype": dtypes.bf16, "swiglu_limit": 7.0},
        {"has_global_scale": True},
        {"block_size_M": 32},
    ):
        p = _problem(**kwargs)
        args, kw = p.legacy_key()
        again = MoeProblem.from_legacy_key(*args, **kw, arch="gfx950", cu_num=256)
        assert again == p and hash(again) == hash(p), kwargs


def test_problem_from_legacy_key_takes_the_legacy_parameters():
    legacy_names = list(
        inspect.signature(legacy.get_2stage_cfgs.__wrapped__).parameters
    )
    ours = [
        n
        for n, prm in inspect.signature(MoeProblem.from_legacy_key).parameters.items()
        if prm.kind is not prm.KEYWORD_ONLY
    ]
    assert ours == legacy_names


def test_problem_rejects_unknown_features_and_inconsistent_shuffle():
    with pytest.raises(ValueError, match="unknown MoeProblem features"):
        _problem().with_features(add={"telepathy"})
    with pytest.raises(ValueError, match="is_shuffled"):
        _problem(is_shuffled=False, opus_weights_shuffled=True)
    assert "telepathy" not in FEATURES


def test_problem_derived_predicates():
    p = _problem(is_ep=True, is_shuffled=True, opus_weights_shuffled=False)
    assert p.is_ep and p.any_shuffled and not p.fully_shuffled
    assert p.quant_type == QuantType.per_Tensor and p.is_g1u1
    assert p.rows_per_expert == 64 * 8 // 256
    assert p.layout.shuffle == "mixed"
    assert _problem(token=1024).shape.m_bucket == 1024


def test_a16w4_situv2_predicates_match_the_legacy_expressions():
    for out in (dtypes.bf16, dtypes.fp16, dtypes.fp32):
        for shuffled in (True, False):
            for doweight in (True, False):
                args = (32, 3072, 3072, 128, 4, out, dtypes.bf16, dtypes.fp4x2)
                args += (
                    QuantType.per_1x32,
                    True,
                    ActivationType.Situv2,
                    doweight,
                    0,
                    0,
                )
                p = MoeProblem.from_legacy_key(
                    *args, is_shuffled=shuffled, arch="gfx950", cu_num=256
                )
                legacy_format = (
                    p.quant_type == QuantType.per_1x32
                    and p.w1.dtype == dtypes.fp4x2
                    and p.act_in.dtype == dtypes.bf16
                    and p.activation.activation == ActivationType.Situv2
                )
                assert p.is_a16w4_situv2 == legacy_format
                assert p.a16w4_situv2_kernel_ok == (
                    legacy_format
                    and out in (dtypes.bf16, dtypes.fp16)
                    and shuffled
                    and not doweight
                )


def test_a16w4_unsupported_rejects_situv2_w1_layouts_the_port_does_not_read(
    monkeypatch,
):
    from aiter.moev2.execute import executor
    from aiter.ops.flydsl.moe_common import GateMode

    monkeypatch.setattr(executor, "get_gfx_runtime", lambda: "gfx950")

    def why(gate_mode, w1_tag=False, scale_tag=False):
        w1 = torch.empty(4, 512, 32, dtype=dtypes.fp4x2)
        w2 = torch.empty(4, 64, 128, dtype=dtypes.fp4x2)
        w1_scale = torch.empty(4 * 512, 2, dtype=dtypes.fp8_e8m0)
        w1.is_shuffled = w2.is_shuffled = True
        w1.gate_up_interleave, w1_scale.gate_up_interleave = w1_tag, scale_tag
        c = executor.Call(
            {
                "w1": w1,
                "w2": w2,
                "w1_scale": w1_scale,
                "bias1": None,
                "bias2": None,
                "expert_mask": None,
                "doweight_stage1": False,
            },
            ActivationType.Situv2,
            QuantType.per_1x32,
            gate_mode,
            None,
            2,
            2,
            4,
            64,
            256,
            True,
            4,
            dtypes.bf16,
        )
        return executor.a16w4_unsupported(c, dtypes.bf16)

    assert why(GateMode.SEPARATED) is None
    assert "pass gate_mode=SEPARATED" in why(GateMode.INTERLEAVE)
    assert "w1 is tagged gate_up_interleave=True" in why(GateMode.SEPARATED, True)
    assert "w1_scale is tagged" in why(GateMode.SEPARATED, scale_tag=True)


def test_call_cache_keys_the_w1_scale_gate_up_tag():
    """A cache hit skips the a16w4 guard, so a GUGU-tagged w1_scale needs its own key."""
    from aiter.moev2.dispatch import call_cache

    def key(tag):
        scale = torch.empty(4 * 32, 2, dtype=dtypes.fp8_e8m0)
        scale.gate_up_interleave = tag
        return call_cache.signature({**_a4w4_op_call(), "w1_scale": scale}, "op")

    assert key(False) is not None
    assert key(True) != key(False)


def _legacy_runs_a16w4(token, model_dim, inter_dim, activation, gate_mode, dtype):
    """Whether legacy dispatch sends this preshuffled bf16-activation MXFP4 call to the
    a16w4 FlyDSL stage 1 or, for interleaved SiLU, to CK-Tile's split-K (bf16 A too)."""
    legacy.get_2stage_cfgs.cache_clear()
    try:
        meta = legacy.get_2stage_cfgs(
            token,
            model_dim,
            inter_dim,
            128,
            8,
            dtype,
            dtypes.bf16,
            dtypes.fp4x2,
            QuantType.per_1x32,
            True,
            activation,
            False,
            0,
            0,
            is_shuffled=True,
            gate_mode=gate_mode,
            gate_up_interleave=gate_mode == GateMode.INTERLEAVE,
            opus_weights_shuffled=True,
        )
    finally:
        legacy.get_2stage_cfgs.cache_clear()
    if (
        activation == ActivationType.Silu
        and gate_mode == GateMode.INTERLEAVE
        and inter_dim % 256 == 0
        and meta.ksplit > 1
    ):
        return meta.stage1.func is legacy.cktile_moe_stage1
    name = getattr(meta.stage1, "keywords", {}).get("kernelName", "")
    return str(name).startswith("flydsl_moe1_abf16_wfp4_")


@pytest.mark.parametrize("arch", ["gfx950", "gfx942", "gfx942_cu80", "gfx1201"])
def test_supports_a16w4_moe_answers_what_the_legacy_dispatch_runs(monkeypatch, arch):
    from moe_dispatch import arch_sim

    acts = (
        ActivationType.Silu,
        ActivationType.Swiglu,
        ActivationType.Situv2,
        ActivationType.Gelu,
    )
    supported = 0
    with arch_sim.simulated_arch(arch) as (gfx, _):
        monkeypatch.setattr(legacy, "cfg_2stages", ({}, {}))
        for activation, inter_dim, model_dim, gate_mode, dtype in itertools.product(
            acts,
            (192, 256, 384, 512, 768),
            (2048, 2880),
            (GateMode.SEPARATED, GateMode.INTERLEAVE),
            (dtypes.bf16, dtypes.fp16),
        ):
            case = (arch, activation, inter_dim, model_dim, gate_mode, dtype)
            query = functools.partial(
                legacy.supports_a16w4_moe,
                activation=activation,
                model_dim=model_dim,
                inter_dim=inter_dim,
                gate_mode=gate_mode,
                dtype=dtype,
            )
            runs = all(
                _legacy_runs_a16w4(
                    t, model_dim, inter_dim, activation, gate_mode, dtype
                )
                for t in (1, 64, 4096)
            )
            if query():
                supported += 1
                assert runs, case
            # SiTUv2 is answered within the a16w4 kernels' shapes and separated
            # layout, which its dispatch does not check.
            elif activation != ActivationType.Situv2 and gfx in ("gfx942", "gfx950"):
                assert not runs, case
            # Only the re-routed Swiglu takes a per-expert bias, on gfx950.
            takes_bias = (
                query()
                and activation == ActivationType.Swiglu
                and gfx == "gfx950"
                and gate_mode == GateMode.SEPARATED
            )
            assert query(has_bias=True) == takes_bias, case
            assert not query(has_expert_mask=True), case
    assert (supported > 0) == (gfx in ("gfx942", "gfx950"))


def test_supports_a16w4_moe_is_the_moev2_query():
    from aiter.moev2.segments import flydsl

    assert legacy.supports_a16w4_moe is flydsl.supports_a16w4_moe
    params = inspect.signature(flydsl.supports_a16w4_moe).parameters.values()
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in params)
    # Swiglu with an inter_dim CK-Tile runs is not an a16w4 FlyDSL route.
    assert not legacy.supports_a16w4_moe(
        activation=ActivationType.Swiglu, model_dim=2880, inter_dim=512
    )
    assert legacy.supports_a16w4_moe(
        activation=ActivationType.Silu, model_dim=2048, inter_dim=384
    )
    assert legacy.supports_a16w4_moe(
        activation=int(ActivationType.Silu), model_dim=2048, inter_dim=384
    )
    assert not legacy.supports_a16w4_moe(
        activation=ActivationType.Silu, model_dim=2048, inter_dim=360
    )
    assert not legacy.supports_a16w4_moe(
        activation=ActivationType.Silu, model_dim=2048, inter_dim=384, gate_mode="bogus"
    )


def test_scale_spec_keeps_the_group_of_unquantized_dtypes():
    assert scale_spec(QuantType.per_1x32, dtypes.bf16).group != ()
    assert scale_spec(QuantType.per_1x32, dtypes.fp4x2).scale_dtype == dtypes.fp8_e8m0
    assert scale_spec(QuantType.No, dtypes.bf16).scale_dtype is None
    assert (
        not ScaleSpec(dtypes.bf16).is_quantized and ScaleSpec(dtypes.fp8).is_quantized
    )


def test_problem_str_is_readable():
    text = str(_problem(is_ep=True))
    assert "M=64" in text and "silu" in text and "features=ep_mask" in text


def test_build_problem_from_a_custom_op_call():
    hidden = torch.empty(3, 64, dtype=dtypes.bf16)
    w1 = torch.empty(4, 32, 64, dtype=dtypes.fp8)
    w2 = torch.empty(4, 64, 16, dtype=dtypes.fp8)
    w1.is_shuffled = w2.is_shuffled = True
    call = {
        name: prm.default
        for name, prm in inspect.signature(legacy.fused_moe).parameters.items()
    }
    call.update(
        hidden_states=hidden,
        w1=w1,
        w2=w2,
        topk_weight=torch.empty(3, 2),
        topk_ids=torch.zeros(3, 2, dtype=torch.int32),
        quant_type=QuantType.per_Tensor,
    )
    p = api.build_problem(api.op_call(call), arch="gfx950", cu_num=256)
    # Legacy keys the dispatch on the padded token count.
    assert (p.shape.m, p.shape.model_dim, p.shape.inter_dim) == (
        legacy.get_padded_M(3),
        64,
        16,
    )
    assert p.shape.experts == 4 and p.shape.topk == 2 and p.fully_shuffled
    assert p.quant_type == QuantType.per_Tensor and p.out_dtype == dtypes.bf16


# 2.2 ops, buffers, plans, capabilities


def test_op_chain_and_buffers():
    assert ops.chain(_problem())[0] is ops.Op.SORT
    assert ops.Op.TAIL not in ops.chain(_problem())
    assert str(buf.Buf("inter", ScaleSpec(dtypes.fp8)))
    with pytest.raises(ValueError):
        buf.Buf("bogus", ScaleSpec(dtypes.fp8))


def test_buf_fields_come_from_declared_sets():
    import numpy as np

    Buf, CALL_INPUT = buf.Buf, buf.CALL_INPUT
    assert Buf("sorted", None).rows == "expert_sorted"
    assert Buf("inter", None).rows == "token_major"
    for bad in (
        {"rows": "v2_sorted"},
        {"rows": "flat"},  # a sort's row order, not an intermediate's
        {"rows": frozenset({"token_major", "typo"})},
        {"rows": frozenset()},
        {"rows": ["token_major"]},
        {"scales": "shuffled"},
        {"pad": -1},
        {"pad": True},
    ):
        with pytest.raises(ValueError):
            Buf("inter", None, **bad)
    v2 = Buf("inter", None, rows="expert_sorted", scales="v2")
    mxmoe = dataclasses.replace(v2, scales="mxmoe")
    assert v2.concrete and not Buf("sorted", None, rows=None).concrete
    assert str(v2) == "inter:expert_sorted:scales=v2"
    assert v2.mismatch(mxmoe) == (
        "reads inter:expert_sorted:scales=v2, gets inter:expert_sorted:scales=mxmoe"
    )
    assert Buf("inter", None, rows="expert_sorted", scales=None).mismatch(mxmoe) is None
    assert Buf("inter", None).mismatch(v2) is not None
    assert (
        Buf("inter", None, pad=None).mismatch(dataclasses.replace(v2, pad=64))
        is not None
    )
    assert Buf("inter", None, pad=None).mismatch(Buf("inter", None, pad=64)) is None
    assert Buf("inter", None).mismatch(Buf("inter", None, pad=64)) is not None
    assert Buf("inter", None, pad=np.int64(8)).pad == 8
    either = Buf("inter", None, rows="expert_sorted", scales=frozenset({"v2", "mxmoe"}))
    assert either.mismatch(mxmoe) is None and either.mismatch(v2) is None
    # A dispatch's received tokens are not the caller's.
    assert CALL_INPUT.mismatch(Buf("tokens", None, rows="received")) is not None
    with pytest.raises(ValueError, match="open field"):
        plan.MoePlan((), "default", boundaries=(Buf("sorted", None, rows=None),))

    from aiter.moev2.migration import a8w8_pt
    from aiter.moev2.segments.sort import Sort

    class AnyRowsSort(Sort):
        name = "sort.any"

        def produces(self, p, params):
            return Buf("sorted", None, rows=None)

    with pytest.raises(ValueError, match="sort.any produces sorted:any rows"):
        resolver.feasible_plans(_problem(), a8w8_pt.SEGMENTS + (AnyRowsSort(),))

    from mori_stand_in import install_mori_stand_in

    install_mori_stand_in()
    from aiter.moev2.segments.grouped_gfx1250 import STAGED, TOKEN_ROWS
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages.base import BatchLayout

    # The gfx1250 dispatch's rows, per `BatchLayout`, are the ones its GEMM reads.
    received = {
        "received" if b.value == "token_major" else b.value for b in BatchLayout
    }
    assert received == TOKEN_ROWS and TOKEN_ROWS <= set(buf.ROWS["tokens"])
    assert STAGED in buf.ROWS["routed_out"]


def test_params_and_frozen_map():
    p = Params(kernel="k", ksplit=0)
    assert p.kernel == "k" and p.replace(ksplit=2).ksplit == 2 and p.ksplit == 0
    assert hash(p) == hash(Params({"ksplit": 0, "kernel": "k"}))
    with pytest.raises(AttributeError):
        _ = p.missing
    with pytest.raises(TypeError):
        p["kernel"] = "x"
    assert FrozenMap({"a": 1}) == FrozenMap({"a": 1})


def test_cap_rejects_with_a_readable_reason():
    fp8 = frozenset({scale_spec(QuantType.per_Tensor, dtypes.fp8)})
    cap = Cap(
        arch=frozenset({"gfx950"}),
        act_in=fp8,
        w1=fp8,
        w2=fp8,
        activation=frozenset({"silu"}),
        features=frozenset({"ep_mask"}),
    )
    assert cap.reject_reason(_problem()) is None
    assert cap.reject_reason(_problem(is_ep=True)) is None
    assert "arch gfx942" in cap.reject_reason(_problem(arch="gfx942"))
    assert "feature bias1" in cap.reject_reason(_problem(has_stage1_bias=True))
    assert "padding" in cap.reject_reason(
        _problem().__class__.from_legacy_key(
            *(_key()[0][:12] + (128, 0)), arch="gfx950", cu_num=256
        )
    )
    assert "extras tuned_table" in cap.reject_reason(_problem(config_file="/t.csv"))
    assert "act_in float8_e4m3fn/per_token not in" in cap.reject_reason(
        _problem(quant=QuantType.per_Token)
    )


def test_segment_without_capabilities_accepts_nothing():
    class Bare(Segment):
        name = "bare"

    assert not Bare().accepts(_problem())
    assert Bare().lossy_values == FrozenMap()


def test_plan_describes_its_structure():
    from aiter.moev2.migration import a8w8_pt

    plans, rejected = resolver.feasible_plans(_problem(), a8w8_pt.SEGMENTS)
    names = sorted(" | ".join(s.name for s in structure) for structure in plans)
    assert names == [
        "impl.whole_graph",
        "sort | quant.a1 | asm.stage1 | quant.inter | ck.gemm2",
        "sort | quant.a1 | ck.gemm1 | quant.inter | ck.gemm2",
    ]
    assert not rejected
    res = resolver.resolve(_problem(), a8w8_pt.SEGMENTS)
    assert res.plan.source in plan.SOURCES
    assert res.plan.structure() and "ck.gemm1" in res.plan.describe()


def test_a_segment_reads_the_last_buffer_of_each_kind_before_it():
    from aiter.moev2.dispatch.buf import Buf
    from aiter.moev2.migration import a8w8_pt
    from aiter.moev2.problem import ScaleSpec
    from aiter.moev2.segments.ck import CkGemm1, CkGemm2
    from aiter.moev2.segments.sort import Sort

    aux = Buf("sorted", None, rows="aux_sorted")

    class AuxSort(Sort):
        name = "sort.aux"

        def produces(self, p, params):
            return aux

    class AuxGemm1(CkGemm1):
        name = "aux.gemm1"

        def reads(self, p):
            return (aux, Buf("tokens", p.act_in))

    class AuxGemm2(CkGemm2):
        name = "aux.gemm2"

        def reads(self, p):
            return (aux, Buf("inter", p.act_in))

    class Bf16Gemm2(CkGemm2):
        name = "bf16.gemm2"

        def reads(self, p):
            return (Buf("sorted", None), Buf("inter", ScaleSpec(dtypes.bf16)))

    extra = (AuxSort(), AuxGemm1(), AuxGemm2(), Bf16Gemm2())
    plans, rejected = resolver.feasible_plans(_problem(), a8w8_pt.SEGMENTS + extra)
    names = sorted(" | ".join(s.name for s in structure) for structure in plans)
    # The GEMM2s read the sort's layout from three segments back.
    assert names == [
        "impl.whole_graph",
        "sort | quant.a1 | asm.stage1 | quant.inter | ck.gemm2",
        "sort | quant.a1 | ck.gemm1 | quant.inter | ck.gemm2",
        "sort.aux | quant.a1 | aux.gemm1 | quant.inter | aux.gemm2",
    ]
    assert list(rejected) == ["bf16.gemm2"]
    assert "reads inter:" in rejected["bf16.gemm2"]
    assert "gets inter:" in rejected["bf16.gemm2"]


# 2.3 kernel names


def _csv_kernel_names():
    import pandas as pd

    names = set()
    configs = _REPO / "aiter" / "configs"
    for csv in sorted(configs.rglob("*fmoe*.csv")):
        if "untuned" in csv.name:
            continue
        df = pd.read_csv(csv)
        for column in ("kernelName1", "kernelName2"):
            if column in df.columns:
                names |= {n for n in df[column] if not kernel_names.is_empty(n)}
    return sorted(names)


def test_every_shipped_kernel_name_parses_and_round_trips():
    names = _csv_kernel_names()
    assert len(names) > 100
    for name in names:
        parsed = kernel_names.parse(name)
        assert parsed is not None and parsed.family in kernel_names.FAMILIES, name
        assert parsed.format() == name


def test_kernel_name_edge_cases():
    assert kernel_names.parse("") is None and kernel_names.parse(float("nan")) is None
    with pytest.raises(kernel_names.KernelNameError):
        kernel_names.parse("totally_new_kernel_family_x")
    assert kernel_names.try_parse("totally_new_kernel_family_x") is None
    # One shipped ASM name declares a length one more than its symbol.
    odd = "_ZN5aiter47fmoe_stage1_bf16_pertokenFp8_g1u1_16x128_4tg_pf2E"
    assert kernel_names.parse(odd).format() == odd


# 2.4 / 2.5 resolver, overrides, explain


def test_overrides_read_the_environment_at_call_time(monkeypatch):
    monkeypatch.setenv("AITER_BYPASS_TUNE_CONFIG", "1")
    monkeypatch.setenv("AITER_KSPLIT", "-1")
    monkeypatch.setenv("AITER_USE_NT", "0")
    monkeypatch.setenv("AITER_ONLINE_TUNE", "1")
    assert overrides.bypass_tuned() and overrides.ksplit_disabled()
    assert overrides.nt_override() == 0 and overrides.online_tune()
    monkeypatch.delenv("AITER_BYPASS_TUNE_CONFIG")
    monkeypatch.delenv("AITER_KSPLIT")
    monkeypatch.delenv("AITER_USE_NT")
    monkeypatch.delenv("AITER_ONLINE_TUNE")
    assert not overrides.bypass_tuned() and not overrides.ksplit_disabled()
    assert overrides.nt_override() == -1 and not overrides.online_tune()


_TUNE_HEADER = (
    "gfx,cu_num,token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,"
    "q_dtype_w,q_type,use_g1u1,doweight_stage1,block_m,ksplit,kernelName1,"
    "kernelName2,run_1stage"
)
_CK_PER_TENSOR = (
    (
        "moe_ck2stages_gemm1_256x32x64x128_1x4_MulABScale_v1_Nswizzle0_Quant1_"
        "MulRoutedWeight1_silu_F8_F8_B16"
    ),
    (
        "moe_ck2stages_gemm2_256x32x64x128_1x4_MulABScaleExpertWeight_v1_Nswizzle0_"
        "Quant1_MulRoutedWeight0_F8_F8_B16"
    ),
)


def test_online_tuning_runs_the_legacy_tuner_as_legacy_does(monkeypatch, tmp_path):
    """AITER_ONLINE_TUNE=1, a key without a row: v2 appends it to `untuned_fmoe.csv`
    beside the main table and runs the legacy tuner on it under the lock legacy takes
    (`online.tune_lock` of that file, and each waiter then runs its own tune), with
    legacy's files and command, then reads the table under that lock and runs the row
    the tuner added, as legacy does (todo 1.3). Outside replace mode v2 reads the whole
    table, as legacy does, so a key another process tuned runs without tuning again.
    The tuner launch (`os.system`) is faked: it appends the row."""
    from moe_dispatch import arch_sim, record
    from moe_dispatch.differential import captured_logs

    import aiter.jit.core as jit_core
    from aiter.jit.core import AITER_CONFIGS
    from aiter.moev2 import envs
    from aiter.moev2.dispatch import online
    from aiter.moev2.migration import a8w8_pt

    real_lock = jit_core.mp_lock
    files = {}
    fp8 = dtypes.fp8
    args = (64, 4096, 384, 128, 8, dtypes.bf16, fp8, fp8)
    args += (QuantType.per_Tensor, True, ActivationType.Silu, True, 0, 0)
    kwargs = {"is_shuffled": True}

    def row(gfx, cu_num, model_dim):
        dims = f"{args[0]},{model_dim},{','.join(map(str, args[2:5]))}"
        key = f"{args[10]},{args[5]},{args[6]},{args[7]},{args[8]},1,1"
        return f"{gfx},{cu_num},{dims},{key},32,0,{','.join(_CK_PER_TENSOR)},0\n"

    def run(side, gfx, cu_num):
        folder = tmp_path / side
        folder.mkdir()
        tune_file = files[side] = folder / "tuned_fmoe.csv"
        # A row of another shape, which no lookup of the key reaches.
        tune_file.write_text(f"{_TUNE_HEADER}\n{row(gfx, cu_num, 7168)}")
        monkeypatch.setattr(
            type(AITER_CONFIGS),
            "AITER_CONFIG_FMOE_FILE",
            property(lambda self: str(tune_file)),
        )
        commands, locks, held = [], [], []

        def tuner(command):
            commands.append(command.replace(str(folder), "<dir>"))
            with open(tune_file, "a") as f:
                f.write(row(gfx, cu_num, args[1]))
            return 0

        def mp_lock(path, **funcs):
            shared = path == online.tune_lock(str(folder / "untuned_fmoe.csv"))
            locks.append((shared, funcs.get("build_after_wait")))
            return real_lock(str(folder / "lock"), **funcs)

        real_read = tuned_table.read_online

        def read_online(path, keys):
            held.append((folder / "lock").exists())
            return real_read(path, keys)

        monkeypatch.setattr(tuned_table, "read_online", read_online)
        monkeypatch.setattr(online.os, "system", tuner)
        monkeypatch.setattr(jit_core, "mp_lock", mp_lock)
        monkeypatch.setattr(legacy, "mp_lock", mp_lock)
        monkeypatch.setattr(legacy, "cfg_2stages", ({}, {}))
        _v2_reads(monkeypatch, ({}, {}))
        with captured_logs() as logs:
            if side == "legacy":
                legacy.get_2stage_cfgs.cache_clear()
                got = legacy.get_2stage_cfgs.__wrapped__(*args, **kwargs)
            else:
                got = a8w8_pt.LOCAL.dispatch_record(args, kwargs)
        untuned = (folder / "untuned_fmoe.csv").read_text()
        hint = [m for _, m in logs if "[Hint]" in m]
        logs = [line for line in logs if "[Hint]" not in line[1]]
        if side == "v2":
            # Every read of the table runs under the tune lock, which a tuner holds
            # while it rewrites the file.
            assert held and all(held)
        return (record.normalize(got), logs, commands, locks, untuned), hint

    monkeypatch.setenv("AITER_ONLINE_TUNE", "1")
    assert AITER_CONFIGS.AITER_CONFIG_FMOE_FILE
    try:
        with arch_sim.simulated_arch("gfx950") as (gfx, cu_num):
            ref, _ = run("legacy", gfx, cu_num)
            tuned.clear_cache()
            v2, hint = run("v2", gfx, cu_num)
            assert v2 == ref
            got, _, commands, locks, untuned = v2
            assert locks == [(True, True)]
            assert got["stage1"]["kw"]["kernelName"] == _CK_PER_TENSOR[0]
            assert len(commands) == 1
            assert "gemm_moe_tune.py -i <dir>/untuned_fmoe.csv" in commands[0]
            assert commands[0].endswith(
                "-o <dir>/tuned_fmoe.csv -o2 <dir>/profile_fmoe.csv --last"
            )
            assert untuned.splitlines()[1] == (
                f"64,4096,384,128,8,ActivationType.Silu,torch.bfloat16,{fp8},{fp8},"
                "QuantType.per_Tensor,1,1"
            )
            assert (
                len(hint) == 1 and "copy it and set AITER_MOEV2_TUNED_TABLE" in hint[0]
            )
            # The tuned row is in the table v2 read after the tune: the key runs it
            # without tuning again.
            p = MoeProblem.from_legacy_key(*args, **kwargs, arch=gfx, cu_num=cu_num)
            assert resolver.resolve(p, a8w8_pt.SEGMENTS).plan.source == "tuned"
            assert len(commands) == 1

            def shaped(model_dim):
                key = (args[0], model_dim, *args[2:])
                return MoeProblem.from_legacy_key(
                    *key, **kwargs, arch=gfx, cu_num=cu_num
                )

            # The file's other rows are read too, and a key another process tuned
            # into it since is found there before the tuner runs.
            assert tuned_table.lookup(shaped(7168)).cells
            with open(files["v2"], "a") as f:
                f.write(row(gfx, cu_num, 5120))
            assert resolver.resolve(shaped(5120), a8w8_pt.SEGMENTS).plan.source == (
                "tuned"
            )
            assert len(commands) == 1
            # AITER_MOEV2_TUNED_TABLE_MODE=replace leaves them out: the key is tuned
            # (again) and only its rows are read.
            user = tmp_path / "user.csv"
            user.write_text(f"{_TUNE_HEADER}\n")
            monkeypatch.setenv(envs.AITER_MOEV2_TUNED_TABLE, str(user))
            monkeypatch.setenv(envs.AITER_MOEV2_TUNED_TABLE_MODE, "replace")
            tuned.clear_cache()
            assert resolver.resolve(p, a8w8_pt.SEGMENTS).plan.source == "tuned"
            assert len(commands) == 2
            assert not tuned_table.lookup(shaped(7168)).cells
            assert not tuned_table.lookup(shaped(5120)).cells
    finally:
        tuned.clear_cache()


def test_threads_missing_a_key_tune_it_once_and_wait_for_its_rows(monkeypatch):
    """AITER_ONLINE_TUNE=1: of the threads that miss a key at once, one runs the tuner
    and the others wait until its rows are read, then find them; a failed tune or read
    of its rows marks nothing, so the next miss, or a thread that waited for it, tunes
    again, as legacy's cached lookup caches no raise."""
    import threading

    from aiter.moev2.dispatch import online

    started, release = threading.Event(), threading.Event()
    runs, reads, seen = [], [], []

    def run_tuner(keys, elsewhere, read):
        runs.append(keys)
        started.set()
        assert release.wait(10)
        read()

    monkeypatch.setattr(online, "_run_tuner", run_tuner)
    monkeypatch.setattr(online, "_tune_file", lambda: "/tuned_fmoe.csv")
    monkeypatch.setattr(online, "_tuned_elsewhere", lambda problem: False)
    monkeypatch.setattr(
        tuned_table, "read_online", lambda path, keys: reads.append(keys)
    )
    fp8 = dtypes.fp8
    args = (64, 4096, 384, 128, 8, dtypes.bf16, fp8, fp8, QuantType.per_Tensor, True)
    args += (ActivationType.Silu, True, 0, 0)

    def problem(token):
        key = (token, *args[1:])
        return MoeProblem.from_legacy_key(*key, arch="gfx950", cu_num=256)

    def waiter():
        online.tune(problem(64))
        seen.append(len(reads))

    tuned.clear_cache()
    try:
        first = threading.Thread(target=online.tune, args=(problem(64),))
        first.start()
        assert started.wait(10)
        second = threading.Thread(target=waiter)
        second.start()
        second.join(0.2)
        assert second.is_alive() and not reads
        release.set()
        for thread in (first, second):
            thread.join(10)
            assert not thread.is_alive()
        assert len(runs) == 1 and seen == [1]
        online.tune(problem(64))
        assert len(runs) == 1

        def failing(keys, elsewhere, read):
            runs.append(keys)
            raise RuntimeError("the tuner failed")

        monkeypatch.setattr(online, "_run_tuner", failing)
        with pytest.raises(RuntimeError, match="the tuner failed"):
            online.tune(problem(128))
        monkeypatch.setattr(online, "_run_tuner", run_tuner)
        online.tune(problem(128))
        assert len(runs) == 3 and len(reads) == 2

        def unreadable(path, keys):
            reads.append(keys)
            raise OSError("truncated")

        monkeypatch.setattr(tuned_table, "read_online", unreadable)
        with pytest.raises(OSError, match="truncated"):
            online.tune(problem(256))
        monkeypatch.setattr(
            tuned_table, "read_online", lambda path, keys: reads.append(keys)
        )
        online.tune(problem(256))
        assert len(runs) == 5 and len(reads) == 4

        attempts, errors = [], []

        def flaky(path, keys):
            attempts.append(keys)
            if len(attempts) == 1:
                raise OSError("truncated")
            reads.append(keys)

        def owner():
            try:
                online.tune(problem(512))
            except OSError:
                errors.append("owner")

        monkeypatch.setattr(tuned_table, "read_online", flaky)
        started.clear()
        release.clear()
        first = threading.Thread(target=owner)
        first.start()
        assert started.wait(10)
        second = threading.Thread(target=online.tune, args=(problem(512),))
        second.start()
        second.join(0.2)
        assert second.is_alive()
        release.set()
        for thread in (first, second):
            thread.join(10)
            assert not thread.is_alive()
        assert errors == ["owner"] and len(runs) == 7 and len(attempts) == 2
        online.tune(problem(512))
        assert len(runs) == 7 and len(reads) == 5
    finally:
        tuned.clear_cache()


def test_online_tunes_of_two_keys_take_turns_on_the_untuned_file(monkeypatch, tmp_path):
    """AITER_ONLINE_TUNE=1: `gemm_moe_tune.py --last` tunes the last row of
    `untuned_fmoe.csv`, so the appends and tunes of two keys, which share that file,
    run in turn (`online.tune_lock`, which legacy takes too): each tuner sees its own
    key last, and the second key is still tuned once the first is done."""
    import threading
    import time

    from aiter.jit.core import AITER_CONFIGS
    from aiter.moev2.dispatch import online

    tune_file = tmp_path / "tuned_fmoe.csv"
    untuned = tmp_path / "untuned_fmoe.csv"
    monkeypatch.setattr(
        type(AITER_CONFIGS),
        "AITER_CONFIG_FMOE_FILE",
        property(lambda self: str(tune_file)),
    )
    seen, started = [], threading.Event()

    def tuner(command):
        started.set()
        # Time for the other key's append to land, were the two not serialized.
        time.sleep(0.5)
        seen.append(untuned.read_text().splitlines()[-1].split(",")[0])
        return 0

    monkeypatch.setattr(online.os, "system", tuner)
    fp8 = dtypes.fp8
    args = (4096, 384, 128, 8, dtypes.bf16, fp8, fp8, QuantType.per_Tensor, True)
    args += (ActivationType.Silu, True, 0, 0)

    def keys(token):
        problem = MoeProblem.from_legacy_key(token, *args, arch="gfx950", cu_num=256)
        return problem.log_keys()

    first = threading.Thread(target=online._run_tuner, args=(keys(64),))
    first.start()
    assert started.wait(10)
    second = threading.Thread(target=online._run_tuner, args=(keys(128),))
    second.start()
    for thread in (first, second):
        thread.join(30)
        assert not thread.is_alive()
    assert seen == ["64", "128"]


def _patch_lookup(monkeypatch, lookup):
    """Make the tuned table give `lookup(problem)` as a problem's row (None: none)."""
    from aiter.moev2.dispatch import tuned_table

    def found(p):
        cells = lookup(p)
        if cells is None:
            return tuned_table.Found()
        return tuned_table.Found(cells=cells, tier=p.shape.m, exact=True)

    monkeypatch.setattr(tuned_table, "lookup", found)


def _v2_reads(monkeypatch, main=None, fp8=None, raw=False):
    """Make v2's tuned table hold the legacy rows `main` and its
    AITER_FLYDSL_STAGE2_FP8=1 table the rows `fp8` (`(primary, fallback)` as legacy's
    reader gives them), as their cells, or as they are with `raw`."""
    from aiter.moev2.dispatch import tuned_table

    columns = tuned.index_columns(False)

    def table(pair):
        held = tuned_table.Table()
        for part, rows in zip((held.cells, held.fallback), pair):
            for key, row in rows.items():
                cells = row if raw else tuned_table.legacy_cells(row, str(key))
                part[tuned_table.legacy_key(columns, key)] = cells
        return held

    if main is not None:
        monkeypatch.setattr(tuned_table, "_active", lambda fhmoe=False: (table(main),))
    if fp8 is not None:
        monkeypatch.setattr(tuned_table, "_shipped_fp8", lambda: (table(fp8), ""))
        monkeypatch.setattr(tuned_table, "_default_fp8", lambda: table(fp8))


def _both_read(monkeypatch, main=None, fp8=None):
    """Give legacy's default table `main` and its AITER_FLYDSL_STAGE2_FP8=1 table `fp8`
    (`(primary, fallback)` as legacy's reader gives them), and v2's tuned table the
    same rows."""
    if main is not None:
        monkeypatch.setattr(legacy, "cfg_2stages", main)
    if fp8 is not None:
        monkeypatch.setattr(legacy, "cfg_2stages_stage2_fp8", fp8)
    _v2_reads(monkeypatch, main, fp8)


def _resolve_with_row(monkeypatch, row):
    from aiter.moev2.migration import a8w8_pt

    _patch_lookup(monkeypatch, lambda problem: row)
    return resolver.resolve(_problem(), a8w8_pt.SEGMENTS)


@pytest.mark.parametrize(
    "row,reason",
    [
        ({"run_1stage": 1, "kernelName1": "", "kernelName2": ""}, "1-stage"),
        (
            {
                "run_1stage": 1,
                "flat": 3,
                "kernelName1": "fmoe_bf16_pertokenMXfp4_g1u1_silu_prefill_1tg_4w_"
                "256mx1_128nx1_ps_fp32gate_route",
                "kernelName2": "",
            },
            "(post-reduction)",
        ),
        (
            {
                "kernelName1": "flydsl_moe1_afp8_wfp8_bf16_t32x128x128",
                "kernelName2": "",
            },
            "no segments",
        ),
        ({"kernelName1": " moe_ck2stages_gemm1_x", "kernelName2": ""}, "blanks"),
        ({"kernelName1": "brand_new_kernel", "kernelName2": ""}, "unknown kernel name"),
        ({"kernelName1": 3.0, "kernelName2": ""}, "not a string"),
    ],
)
def test_rows_of_unported_kernels_are_declined_silently(
    monkeypatch, caplog, row, reason
):
    # caplog listens on the root logger; aiter's logger does not propagate.
    monkeypatch.setattr(logging.getLogger("aiter"), "propagate", True)
    res = _resolve_with_row(monkeypatch, row)
    assert res.plan is None and reason in res.declined
    with caplog.at_level(logging.INFO, logger="aiter"):
        res.emit()
    assert not res.logs and caplog.text == ""


def test_a_declined_call_runs_on_legacy(monkeypatch):
    from aiter.moev2 import paths
    from aiter.moev2.migration import a8w8_pt, local

    prepares = []

    def prologue(call, remap, *, prepare=True, derived=None):
        prepares.append(prepare)
        return {"hidden_states": torch.empty(2, 64)}

    monkeypatch.setattr(a8w8_pt.LOCAL, "dispatch", lambda *a, **k: None)
    monkeypatch.setattr(local.executor, "prologue", prologue)
    monkeypatch.setattr(local.executor, "a16w4_unsupported", lambda c, q: None)
    monkeypatch.setattr(api, "dispatch_key", lambda c, *_: ((), {}, None))
    assert a8w8_pt.PATH.run({}) is paths.DECLINED
    assert prepares == [False]
    # Calls legacy rejects with the a16w4 NotImplementedError: declined on the preview.
    prepares.clear()
    monkeypatch.setattr(a8w8_pt.LOCAL, "dispatch", lambda *a, **k: pytest.fail())
    monkeypatch.setattr(local.executor, "a16w4_unsupported", lambda c, q: "bias")
    assert a8w8_pt.PATH.run({}) is paths.DECLINED
    assert prepares == [False]


def test_explain_lists_problem_structures_and_choice(monkeypatch, caplog):
    from aiter.moev2.migration import a8w8_pt

    # caplog listens on the root logger; aiter's logger does not propagate.
    monkeypatch.setattr(logging.getLogger("aiter"), "propagate", True)
    monkeypatch.setenv("AITER_MOE_EXPLAIN", "1")
    _patch_lookup(monkeypatch, lambda problem: None)
    res = resolver.resolve(_problem(), a8w8_pt.SEGMENTS)
    text = "\n".join(res.explain)
    assert "problem: gfx950 M=64" in text and "feasible structures (3)" in text
    assert "tuned lookup: miss" in text and "(fp8_per_tensor[otherwise])" in text
    assert "selected" in text
    with caplog.at_level(logging.INFO, logger="aiter"):
        res.emit()
    assert resolver.EXPLAIN_PREFIX + "problem:" in caplog.text
    monkeypatch.delenv("AITER_MOE_EXPLAIN")
    assert resolver.resolve(_problem(), a8w8_pt.SEGMENTS).explain == ()


def test_default_resolution_logs_like_legacy(monkeypatch):
    from aiter.moev2.migration import a8w8_pt

    _patch_lookup(monkeypatch, lambda problem: None)
    res = resolver.resolve(_problem(), a8w8_pt.SEGMENTS)
    (_, first), (_, second) = res.logs
    assert first.startswith("run_1stage = False, xbf16 = False, ksplit = 0 q_type = ")
    assert second.startswith("[fused_moe] using 2stage default for ('gfx950', 256, 64,")
    assert res.metadata.stage1.func.__name__ == "ck_moe_stage1"


# 2.6 a8w8_pt


def test_no_one_stage_heuristic_for_per_tensor():
    # a8w8_pt has no 1-stage segment: the legacy default never picks 1-stage for it.
    for table in legacy.fused_moe_1stage_dict.values():
        for key in table:
            assert key[1] != QuantType.per_Tensor, key


def test_op_call_matches_what_legacy_passes_to_the_custom_op(monkeypatch):
    import re

    seen = {}

    def fake_op(**kwargs):
        seen.update(kwargs)
        return "out"

    monkeypatch.setattr(legacy, "fused_moe_", fake_op)
    scatter = types.SimpleNamespace(
        source_token_map=torch.zeros(3, dtype=torch.int32),
        arena_handle=11,
        combine_input_offset=12,
        slot_stride_bytes=13,
        max_tokens_per_rank=14,
        world_size=15,
        combine_quant_bits=8,
        post_norm_combine=False,
    )
    for extra in (
        {},
        {
            "stage2_scatter": scatter,
            "block_size_M": 64,
            "quant_type_a": QuantType.per_Tensor,
        },
    ):
        seen.clear()
        call = {
            name: prm.default
            for name, prm in inspect.signature(legacy.fused_moe).parameters.items()
        }
        call.update(
            hidden_states="h", w1="w1", w2="w2", topk_weight="tw", topk_ids="ti",
            activation=ActivationType.Gelu, quant_type=QuantType.per_Tensor, **extra,
        )  # fmt: skip
        assert legacy.fused_moe(**call) == "out"
        assert api.op_call(call) == seen
    # GEMM2 and the combine disagree on who applies the route weights.
    for post_norm_combine, rms_weight in ((True, None), (False, torch.empty(4))):
        call.update(
            stage2_scatter=types.SimpleNamespace(
                **{**vars(scatter), "post_norm_combine": post_norm_combine}
            ),
            post_gemm2_rms_weight=rms_weight,
        )
        with pytest.raises(ValueError, match="post_gemm2_rms_weight") as error:
            legacy.fused_moe(**call)
        with pytest.raises(ValueError, match=re.escape(str(error.value))):
            api.op_call(call)


def _per_tensor_op_call():
    call = {
        name: prm.default
        for name, prm in inspect.signature(legacy.fused_moe_fake).parameters.items()
    }
    call.update(
        hidden_states=torch.empty(2, 64, dtype=dtypes.bf16),
        w1=torch.empty(4, 32, 64, dtype=dtypes.fp8),
        w2=torch.empty(4, 64, 16, dtype=dtypes.fp8),
        topk_weight=torch.empty(2, 2),
        topk_ids=torch.zeros(2, 2, dtype=torch.int32),
        quant_type=QuantType.per_Tensor.value,
    )
    call["w1"].is_shuffled = call["w2"].is_shuffled = True
    return call


def test_claims_only_per_tensor_fp8(monkeypatch):
    from aiter.moev2.migration import a8w8_pt, local

    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx950")
    call = _per_tensor_op_call()
    assert a8w8_pt.claims(call) and a8w8_pt.why_not(call) is None
    for limit in (0, 0.0, float("inf"), 7.0):
        assert a8w8_pt.claims({**call, "swiglu_limit": limit}), limit
    # Any valid limit: the segments decline a clamp their kernels do not apply.
    for activation, limit in (
        (ActivationType.Gelu, 3.0),
        (ActivationType.GeluTanh, -1.0),
        (ActivationType.Swiglu, 7.0),
        (ActivationType.Swiglu, 3.0),
    ):
        changed = {**call, "activation": activation.value, "swiglu_limit": limit}
        assert a8w8_pt.why_not(changed) is None, activation
    for activation in (ActivationType.Silu, ActivationType.Swiglu):
        negative = {**call, "activation": activation.value, "swiglu_limit": -1.0}
        assert a8w8_pt.why_not(negative) == "swiglu_limit=-1.0", activation
    # Padding is ignored: the padded weights are zero.
    assert a8w8_pt.claims({**call, "hidden_pad": 64, "intermediate_pad": 64})
    # Gate-only Relu2 runs on CK (#9185): gfx950, fp8, without doweight_stage1.
    relu2 = {
        **call,
        "activation": ActivationType.Relu2.value,
        "w1": torch.empty(4, 16, 64, dtype=dtypes.fp8),
    }
    assert a8w8_pt.why_not(relu2) is None
    for change in (
        {"doweight_stage1": True},
        {
            "w1": torch.empty(4, 16, 64, dtype=torch.int8),
            "w2": torch.empty_like(call["w2"], dtype=torch.int8),
        },
    ):
        assert a8w8_pt.why_not({**relu2, **change}) == (
            "Relu2 off gfx950, with int8 weights or with doweight_stage1"
        ), change
    for activation in (
        ActivationType.Gelu,
        ActivationType.Swiglu,
        ActivationType.GeluTanh,
    ):
        assert a8w8_pt.claims({**call, "activation": activation.value}), activation
    assert a8w8_pt.claims({**call, "quant_dtype_a2": dtypes.fp8})
    for change in (
        {"quant_type": QuantType.per_Token.value},
        {"activation": ActivationType.Situv2.value},
        {"activation": ActivationType.Relu2.value},  # g1u1
        {"bias1": torch.empty(1)},
        {"w1": torch.empty(4, 32, 64, dtype=torch.int8)},
        {"w1": torch.empty(4, 16, 64, dtype=dtypes.fp8)},  # g1u0
        {"dtype": torch.float32},
        {"herd_topk": 1},
        {"deterministic": True},
        {"w1_global_scale": torch.empty(4, 2)},
        {"w2_global_scale": torch.empty(4)},
        {"post_gemm2_rms_weight": torch.empty(64)},
    ):
        assert not a8w8_pt.claims({**call, **change}), change
        assert a8w8_pt.why_not({**call, **change}), change
    register_presorted_moe({"M": 2})
    try:
        assert not a8w8_pt.claims(call)
    finally:
        register_presorted_moe(None)
    assert a8w8_pt.claims(call)
    # v2 tunes a key online as legacy does (`dispatch.online`).
    monkeypatch.setenv("AITER_ONLINE_TUNE", "1")
    assert a8w8_pt.claims(call)
    monkeypatch.delenv("AITER_ONLINE_TUNE")
    for arch in ("gfx1250", "gfx1201"):
        monkeypatch.setattr(local, "get_gfx_runtime", lambda arch=arch: arch)
        assert not a8w8_pt.claims(call), arch
    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx942")
    assert a8w8_pt.claims(call) and not a8w8_pt.claims(relu2)


def _a16w16_op_call(dtype=dtypes.bf16):
    call = _per_tensor_op_call()
    call.update(
        hidden_states=torch.empty(2, 64, dtype=dtype),
        w1=torch.empty(4, 32, 64, dtype=dtype),
        w2=torch.empty(4, 64, 16, dtype=dtype),
        w1_scale=None,
        w2_scale=None,
        quant_type=QuantType.No.value,
    )
    return call


def test_claims_use_the_live_arch_on_multi_target_builds(monkeypatch, live_chip_info):
    """A multi-target build: get_gfx() names an arch the path declines, the GPU is one
    it claims. Setting GPU_ARCHS would not do: `get_gfx_custom_op` caches a layer below
    the two caches this can clear, so what it returns then depends on the environment.
    """
    from aiter.moev2.migration import local

    modules = _local_path_modules()
    for module in (live_chip_info, local, *modules):
        if hasattr(module, "get_gfx"):  # also catch a path that imports it for itself
            monkeypatch.setattr(module, "get_gfx", lambda: "gfx1250")
    for module in modules:
        arch = module.ARCHS[0]
        monkeypatch.setattr(local, "get_gfx_runtime", lambda arch=arch: arch)
        assert module.claims(_claimed_op_call(module.NAME)), module.NAME


def test_a_module_first_imported_in_a_simulation_follows_the_later_ones(
    monkeypatch, tmp_path, live_chip_info
):
    """Kernel modules load at launch, inside a simulation, and bind its fake chip-info."""
    from moe_dispatch import arch_sim

    name = "_late_chip_info_user"
    (tmp_path / f"{name}.py").write_text(
        "from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, name, raising=False)

    with arch_sim.simulated_arch("gfx942"):
        late = importlib.import_module(name)
        assert (late.get_gfx_runtime(), late.get_cu_num()) == ("gfx942", 304)
    assert late.get_cu_num is live_chip_info.get_cu_num
    assert late.get_gfx_runtime is live_chip_info.get_gfx_runtime
    with arch_sim.simulated_arch("gfx942_cu80"):
        assert late.get_cu_num() == 80
    with arch_sim.simulated_arch("gfx1201"):
        assert late.get_gfx_runtime() == "gfx1201"


def test_claims_only_unquantized_16_bit(monkeypatch):
    from aiter.moev2.migration import a8w8_pt, a16w16, local

    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx950")
    for dtype in (dtypes.bf16, dtypes.fp16):
        call = _a16w16_op_call(dtype)
        assert a16w16.claims(call) and not a8w8_pt.claims(call)
    assert not a16w16.claims(_per_tensor_op_call())
    call = _a16w16_op_call()
    for activation in (ActivationType.Swiglu, ActivationType.GeluTanh):
        assert a16w16.claims({**call, "activation": activation.value}), activation
    for change in (
        {"quant_type": QuantType.per_Token.value},
        {"quant_type_a": QuantType.per_Tensor.value},
        {"activation": ActivationType.Situv2.value},
        {"bias2": torch.empty(1)},
        {"w2": torch.empty(4, 64, 16, dtype=dtypes.fp8)},
        {"dtype": torch.float32},
    ):
        assert not a16w16.claims({**call, **change}), change
    # g1u0: the ranking runs the 1-stage `fmoe` keys and declines the rest.
    assert a16w16.claims({**call, "w1": torch.empty(4, 16, 64, dtype=dtypes.bf16)})
    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx1201")
    assert a16w16.why_not(call) == a16w16.GFX1201_CK
    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx1250")
    assert not a16w16.claims(call)


_LOCAL_PATHS = (
    "a8w8_pt",
    "a16w16",
    "a8w8_ptok",
    "a8w8_blockscale",
    "a4w4",
    "a16w4",
    "a16wi4",
    "a8w4",
    "mxfp8",
)


def _local_path_modules():
    import importlib

    return [importlib.import_module(f"aiter.moev2.migration.{n}") for n in _LOCAL_PATHS]


def _fp8_op_call(quant_type):
    call = _per_tensor_op_call()
    call["quant_type"] = quant_type.value
    return call


def _int_op_call(quant_type, weights):
    """int8 weights, or int4 packed eight to a uint32 (K / 8 columns)."""
    call = _fp8_op_call(quant_type)
    if weights == "i8":
        call.update(
            w1=torch.empty(4, 32, 64, dtype=dtypes.i8),
            w2=torch.empty(4, 64, 16, dtype=dtypes.i8),
        )
    else:
        call.update(
            w1=torch.empty(4, 32, 8, dtype=torch.uint32),
            w2=torch.empty(4, 64, 2, dtype=torch.uint32),
        )
    return call


def _a4w4_op_call():
    """MXFP4 activations and weights: fp4 packed two to a byte (K / 2 columns)."""
    call = _fp8_op_call(QuantType.per_1x32)
    call.update(
        w1=torch.empty(4, 32, 32, dtype=dtypes.fp4x2),
        w2=torch.empty(4, 64, 8, dtype=dtypes.fp4x2),
    )
    return call


def _a16w4_problem(
    activation=ActivationType.Situv2,
    g1u1=True,
    token=64,
    shape=(7168, 256, 256, 8),
    arch="gfx950",
    **kwargs,
):
    args = (token, *shape, dtypes.bf16, dtypes.bf16, dtypes.fp4x2)
    args += (QuantType.per_1x32, g1u1, activation, False, 0, 0)
    kwargs.setdefault("is_shuffled", True)
    return MoeProblem.from_legacy_key(*args, **kwargs, arch=arch, cu_num=256)


def _a16wi4_op_call():
    """bf16 activations into int4 weights: two to a byte (K / 2 columns)."""
    return {
        **_a4w4_op_call(),
        "w1": torch.empty(4, 32, 32, dtype=dtypes.i4x2),
        "w2": torch.empty(4, 64, 8, dtype=dtypes.i4x2),
    }


def _a16wi4_problem(activation=ActivationType.Silu, token=64, doweight=False, **kwargs):
    args = (token, 7168, 256, 384, 8, dtypes.bf16, dtypes.bf16, dtypes.i4x2)
    args += (QuantType.per_1x32, True, activation, doweight, 0, 0)
    kwargs.setdefault("is_shuffled", True)
    return MoeProblem.from_legacy_key(*args, **kwargs, arch="gfx950", cu_num=256)


def _a8w4_problem(activation=ActivationType.Silu, token=64, arch="gfx950", **kwargs):
    args = (token, 7168, 256, 256, 8, dtypes.bf16, dtypes.fp8, dtypes.fp4x2)
    args += (QuantType.per_1x32, True, activation, False, 0, 0)
    kwargs.setdefault("is_shuffled", True)
    return MoeProblem.from_legacy_key(*args, **kwargs, arch=arch, cu_num=256)


_FP8_SEPARATED = "fp8 activations with separated gate/up (legacy raises)"


def test_a8w4_swiglu_ranks_ck_tile_for_interleaved_and_declines_separated():
    """An a8w4 Swiglu with gate and up interleaved runs CK-Tile, at any clamp; with
    gate and up separated it has no kernel on gfx950: declined, and legacy raises."""
    from aiter.moev2.dispatch.ranking import _structures
    from aiter.moev2.dispatch.ranking_table import CKTILE_2STAGE, RANKING

    entry = next(e for e in RANKING if e.name == "a8w4_swiglu")
    for limit in (7.0, 3.0):
        p = _a8w4_problem(
            ActivationType.Swiglu, token=16, swiglu_limit=limit, **_interleaved()
        )
        _, structures, legacy = entry.region_for(p)
        assert (structures, legacy) == (_structures([CKTILE_2STAGE]), None), limit
        p = _a8w4_problem(ActivationType.Swiglu, token=16, swiglu_limit=limit)
        assert entry.region_for(p)[2] == _FP8_SEPARATED, limit


def _mxfp8_problem(activation=ActivationType.Silu, token=64, **kwargs):
    args = (token, 6144, 512, 256, 8, dtypes.bf16, dtypes.fp8, dtypes.fp8)
    args += (QuantType.per_1x32, True, activation, False, 0, 0)
    kwargs.setdefault("is_shuffled", True)
    return MoeProblem.from_legacy_key(*args, **kwargs, arch="gfx950", cu_num=256)


def _a16w4_resolve(monkeypatch, problem, row=None):
    from aiter.moev2.migration import a16w4

    _patch_lookup(monkeypatch, lambda p: row)
    return resolver.resolve(problem, a16w4.SEGMENTS)


def _claimed_op_call(path_name):
    """A `fused_moe_` call the local path `path_name` claims."""
    return {
        "a8w8_pt": _per_tensor_op_call,
        "a16w16": _a16w16_op_call,
        "a8w8_ptok": lambda: _fp8_op_call(QuantType.per_Token),
        "a8w8_blockscale": lambda: _fp8_op_call(QuantType.per_1x128),
        "a8w8_pt_i8": lambda: _int_op_call(QuantType.per_Tensor, "i8"),
        "a8w8_ptok_i8": lambda: _int_op_call(QuantType.per_Token, "i8"),
        "a8w8_ptok_i4": lambda: _int_op_call(QuantType.per_Token, "i4"),
        "a4w4": _a4w4_op_call,
        "a16w4": lambda: {**_a4w4_op_call(), "activation": ActivationType.Situv2.value},
        "a16wi4": _a16wi4_op_call,
        "a8w4": lambda: {**_a4w4_op_call(), "quant_dtype_a": dtypes.fp8},
        "mxfp8": lambda: _fp8_op_call(QuantType.per_1x32),
    }[path_name]()


def test_the_paths_take_disjoint_keys():
    i8, u32 = dtypes.i8, torch.uint32
    owners = (
        ("a8w8_pt", _problem()),
        ("a8w8_pt", _problem(fp8=i8)),
        ("a16w16", _problem(quant=QuantType.No, fp8=dtypes.bf16)),
        ("a8w8_ptok", _problem(quant=QuantType.per_Token)),
        ("a8w8_ptok", _problem(quant=QuantType.per_Token, fp8=i8)),
        ("a8w8_ptok", _problem(quant=QuantType.per_Token, w=u32)),
        ("a8w8_blockscale", _problem(quant=QuantType.per_1x128)),
        ("a4w4", _problem(quant=QuantType.per_1x32, fp8=dtypes.fp4x2)),
        ("a16w4", _a16w4_problem()),
        ("a16w4", _a16w4_problem(activation=ActivationType.Swiglu)),
        ("a16w4", _a16w4_problem(activation=ActivationType.Relu2, g1u1=False)),
        ("a16w4", _a16w4_problem(activation=ActivationType.Gelu)),
        ("a16wi4", _a16wi4_problem()),
        ("a16wi4", _a16wi4_problem(activation=ActivationType.Situv2)),
        ("a8w4", _a8w4_problem()),
        ("a8w4", _a8w4_problem(activation=ActivationType.Swiglu)),
        ("mxfp8", _mxfp8_problem()),
        ("mxfp8", _mxfp8_problem(activation=ActivationType.Swiglu)),
    )
    modules = _local_path_modules()
    for owner, p in owners:
        assert [m.NAME for m in modules if m.takes(p)] == [owner], p
    for p in (_problem(w=u32), _problem(quant=QuantType.per_Token, w=torch.int4)):
        assert not any(m.takes(p) for m in modules), p


def test_claims_int8_and_int4_weights(monkeypatch):
    from aiter.moev2.migration import a8w8_pt, a8w8_ptok, local

    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx950")
    modules = _local_path_modules()
    for quant, weights, owner in (
        (QuantType.per_Tensor, "i8", a8w8_pt),
        (QuantType.per_Token, "i8", a8w8_ptok),
        (QuantType.per_Token, "i4", a8w8_ptok),
    ):
        call = _int_op_call(quant, weights)
        assert [m.NAME for m in modules if m.claims(call)] == [owner.NAME], weights
        mixed = {**call, "w2": torch.empty(4, 64, 16, dtype=dtypes.fp8)}
        assert not owner.claims(mixed), weights
    assert not a8w8_pt.claims(_int_op_call(QuantType.per_Tensor, "i4"))
    # int8 with doweight_stage1 stays on legacy; fp8 with it does not.
    doweight = {"doweight_stage1"}
    for quant, owner in (
        (QuantType.per_Tensor, a8w8_pt),
        (QuantType.per_Token, a8w8_ptok),
    ):
        assert not owner.claims({**_int_op_call(quant, "i8"), "doweight_stage1": True})
        assert owner.claims({**_fp8_op_call(quant), "doweight_stage1": True})
        i8 = _problem(quant=quant, fp8=dtypes.i8).with_features(add=doweight)
        assert not owner.takes(i8)
        assert owner.takes(_problem(quant=quant).with_features(add=doweight))


def test_gfx1201_claims_no_ck_format(monkeypatch):
    """gfx1201 (1b.2): aiter builds, tests and ships no CK MoE module there, so no path
    claims a call legacy would run on CK (path a16w16 names why), nor takes its key;
    path a16w16 takes only the problems of its small-M kernel (the call fact
    `bf16_small_m`)."""
    from aiter.moev2.migration import a16w16, local
    from aiter.moev2.problem import CallFacts

    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx1201")
    modules = {m.NAME: m for m in _local_path_modules()}
    for base in (
        *("a16w16", "a8w8_pt", "a8w8_ptok", "a8w8_blockscale", "a8w8_ptok_i4"),
        *("a8w8_pt_i8", "a8w8_ptok_i8", "a4w4", "a16w4", "a16wi4", "a8w4", "mxfp8"),
    ):
        call = _claimed_op_call(base)
        assert not any(m.claims(call) for m in modules.values()), base
    assert a16w16.why_not(_claimed_op_call("a16w16")) == a16w16.GFX1201_CK
    i8, u32, bf16 = dtypes.i8, torch.uint32, dtypes.bf16
    for quant, a, w in (
        (QuantType.No, bf16, None),
        (QuantType.per_Tensor, None, None),
        (QuantType.per_Token, None, None),
        (QuantType.per_Token, None, u32),
        (QuantType.per_1x128, None, None),
        (QuantType.per_Tensor, i8, None),
        (QuantType.per_Token, i8, None),
    ):
        p = _problem(arch="gfx1201", cu_num=32, quant=quant, fp8=a, w=w)
        assert not any(m.takes(p) for m in modules.values()), (quant, a, w)
    p = _problem(arch="gfx1201", cu_num=32, quant=QuantType.No, fp8=bf16)
    assert a16w16.takes(dataclasses.replace(p, call=CallFacts(bf16_small_m=True)))


def _small_m_call(token=4, inter_dim=128, device="cuda", **change):
    """A `fused_moe_` call of legacy's gfx1201 bf16 small-M kernel shapes (expanded,
    so the weights take no memory)."""

    def tensor(*shape, dtype=dtypes.bf16):
        return torch.empty(1, dtype=dtype, device=device).expand(*shape)

    call = _a16w16_op_call()
    call.update(
        hidden_states=tensor(token, 2048),
        w1=tensor(256, 2 * inter_dim, 2048),
        w2=tensor(256, 2048, inter_dim),
        topk_weight=tensor(token, 8, dtype=dtypes.fp32),
        topk_ids=tensor(token, 8, dtype=dtypes.i32),
        activation=ActivationType.Silu.value,
    )
    call.update(change)
    return call


def _legacy_small_m(call):
    """`_fused_moe_impl`'s own check, as it calls it for `call`."""
    from aiter.ops.flydsl.moe_common import GateMode
    from aiter.ops.moe_limits import normalize_swiglu_limit

    names = inspect.signature(legacy._can_use_bf16_g1u1_small_m_direct).parameters
    kwargs = {name: call.get(name) for name in names}
    kwargs.update(
        activation=ActivationType(call["activation"]),
        quant_type=QuantType(call["quant_type"]),
        dtype=call["dtype"] or call["hidden_states"].dtype,
        swiglu_limit=normalize_swiglu_limit(call["swiglu_limit"]),
        gate_mode=GateMode(call["gate_mode"]),
        stage2_scatter=None,
    )
    return legacy._can_use_bf16_g1u1_small_m_direct(**kwargs)


def _problem_of(call):
    """The gfx1201 `MoeProblem` of a `fused_moe_` call, without call facts."""
    return api.build_problem(call, arch="gfx1201", cu_num=32)


def _small_m_plan(call):
    """The structure path a16w16 runs `call` with (its call facts)."""
    from aiter.moev2.migration import a16w16, local

    problem = dataclasses.replace(_problem_of(call), call=local.call_facts(call))
    plan, _ = a16w16.LOCAL.call_plan(problem, None)
    return plan.structure()[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA tensors")
def test_gfx1201_small_m_calls_run_the_small_m_kernel(monkeypatch):
    """`_fused_moe_impl` runs `fmoe_g1u1_bf16_small_m` ahead of its dispatch on
    gfx1201; path a16w16 claims exactly those calls and runs them on `hip.small_m`
    (the call fact `bf16_small_m`); the rest of a bucket would run on CK, which aiter
    does not support there."""
    from moe_dispatch import arch_sim

    from aiter.moev2 import envs, paths
    from aiter.moev2.migration import a16w16
    from aiter.moev2.segments import small_m

    shuffled = torch.empty(1, dtype=dtypes.bf16, device="cuda").expand(256, 256, 2048)
    shuffled.is_shuffled, shuffled.aiter_shuffle_layout = True, (16, 16)
    other = torch.empty(1, dtype=dtypes.bf16, device="cuda").expand(256, 256, 2048)
    other.is_shuffled, other.aiter_shuffle_layout = True, (32, 16)
    with arch_sim.simulated_arch("gfx1201"):
        for call, taken in (
            (_small_m_call(), True),
            (_small_m_call(token=16, inter_dim=256), True),
            (_small_m_call(token=5), False),
            (_small_m_call(inter_dim=192), False),
            (_small_m_call(device="cpu"), False),
            (_small_m_call(w1=shuffled), True),
            (_small_m_call(w1=other), False),
            (_small_m_call(swiglu_limit=0.0), True),
            (_small_m_call(swiglu_limit=3.0), False),
            (_small_m_call(activation=ActivationType.Gelu.value), False),
            (_small_m_call(dtype=dtypes.fp16), False),
            (_small_m_call(doweight_stage1=True), False),
            (_small_m_call(splitk=2), False),
            (_small_m_call(hidden_pad=64), False),
            (_small_m_call(expert_mask=torch.ones(256, dtype=torch.int32)), False),
        ):
            assert small_m.small_m_inputs(call) is _legacy_small_m(call) is taken
            assert a16w16.claims(call) is taken
            if taken:
                assert _small_m_plan(call) == ("hip.small_m",)
            else:
                assert a16w16.why_not(call) == a16w16.GFX1201_CK
        # 12 and 16 tokens share a bucket: the call facts tell them apart.
        monkeypatch.setenv(envs.AITER_MOEV2, "a16w16")
        envs.reload()
        call_cache.clear()
        try:
            twelve, sixteen = _small_m_call(token=12), _small_m_call(token=16)
            assert paths.route_to_v2(twelve, "op") is None
            assert paths.route_to_v2(sixteen, "op") is a16w16.PATH
        finally:
            monkeypatch.delenv(envs.AITER_MOEV2)
            envs.reload()
            call_cache.clear()
    with arch_sim.simulated_arch("gfx950"):
        assert not small_m.small_m_inputs(_small_m_call())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA tensors")
def test_the_small_m_segment_launches_the_kernel_as_legacy(monkeypatch):
    """`hip.small_m` launches `fmoe_g1u1_bf16_small_m` (mocked: no gfx1201 here) with
    the arguments legacy's `fused_moe_g1u1_bf16_small_m_direct` passes, logs nothing,
    as legacy's branch ahead of its dispatch, and reads no tuned row."""
    from moe_dispatch import arch_sim
    from moe_dispatch.differential import captured_logs

    import aiter
    from aiter.moev2.migration import a16w16

    launches = []
    monkeypatch.setattr(aiter, "fmoe_g1u1_bf16_small_m", lambda *a: launches.append(a))

    def call_of(token, output=None):
        def tensor(*shape, dtype=dtypes.bf16):
            return torch.empty(*shape, dtype=dtype, device="cuda")

        call = _small_m_call(token=token)
        call.update(
            hidden_states=tensor(token, 2048),
            w1=tensor(256, 256, 2048),
            w2=tensor(256, 2048, 128),
            topk_weight=tensor(token, 8, dtype=dtypes.fp32),
            topk_ids=torch.zeros(token, 8, dtype=dtypes.i32, device="cuda"),
            output=output,
        )
        return call

    def legacy_launch(call):
        legacy.fused_moe_g1u1_bf16_small_m_direct(
            *(
                call[n]
                for n in ("hidden_states", "w1", "w2", "topk_weight", "topk_ids")
            ),
            dtype=dtypes.bf16,
            output=call["output"],
        )
        return launches.pop()

    def assert_same(v2, old, call):
        # The inputs are the call's own tensors, contiguous; output and workspace
        # are allocated alike (or the caller's output).
        assert len(v2) == len(old) == 10
        names = ("hidden_states", "w1", "w2", "topk_ids", "topk_weight")
        assert all(a is b is call[n] for a, b, n in zip(v2[1:6], old[1:6], names))
        for a, b in (v2[0], old[0]), (v2[6], old[6]):
            assert (a.shape, a.dtype, a.device) == (b.shape, b.dtype, b.device)
        assert v2[7:] == old[7:] == (8, False, False)

    with arch_sim.simulated_arch("gfx1201"):
        for token, output in (
            (4, None),
            (16, torch.empty(16, 2048, dtype=dtypes.bf16)),
        ):
            output = None if output is None else output.cuda()
            call = call_of(token, output)
            with captured_logs() as logs:
                out = a16w16.LOCAL.run(dict(call))
            assert logs == [], logs
            v2 = launches.pop()
            assert out is v2[0] and (output is None or out is output)
            assert_same(v2, legacy_launch(call), call)
    # A tuned row of the key is not read.
    with arch_sim.simulated_arch("gfx1201"):
        row = {"kernelName1": "moe_ck2stages_gemm1_256x32x64x128_1x4_TypeCast_v3"}
        _patch_lookup(monkeypatch, lambda p: row)
        call = call_of(8)
        with captured_logs() as logs:
            a16w16.LOCAL.run(dict(call))
        assert logs == [], logs
        assert_same(launches.pop(), legacy_launch(call), call)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA tensors")
def test_a_small_m_call_reads_no_tuned_table(monkeypatch):
    """Legacy runs its gfx1201 small-M kernel before its dispatch reads a tuned table:
    v2 runs or resolves such a call without looking its key up, so it neither tunes
    the key online nor declines the call over its row, and does not raise over
    AITER_CONFIG_FMOE for it. The other calls of the bucket are not claimed."""
    from moe_dispatch import arch_sim

    import aiter
    from aiter.moev2 import paths
    from aiter.moev2.dispatch import online
    from aiter.moev2.migration import a16w16

    lookups, tunes = [], []

    def lookup(problem):
        lookups.append(problem)
        return tuned_table.Found()

    monkeypatch.setattr(tuned_table, "lookup", lookup)
    monkeypatch.setattr(online, "tune", tunes.append)
    monkeypatch.setattr(aiter, "fmoe_g1u1_bf16_small_m", lambda *a: None)
    monkeypatch.setenv("AITER_ONLINE_TUNE", "1")
    call = _small_m_call()
    call.update(
        hidden_states=torch.empty(4, 2048, dtype=dtypes.bf16, device="cuda"),
        w1=torch.empty(256, 256, 2048, dtype=dtypes.bf16, device="cuda"),
        w2=torch.empty(256, 2048, 128, dtype=dtypes.bf16, device="cuda"),
        topk_weight=torch.empty(4, 8, dtype=dtypes.fp32, device="cuda"),
        topk_ids=torch.zeros(4, 8, dtype=dtypes.i32, device="cuda"),
    )
    tuned.clear_cache()
    try:
        with arch_sim.simulated_arch("gfx1201"):
            a16w16.LOCAL.run(dict(call))
            assert lookups == tunes == []
            resolution = a16w16.LOCAL.resolve_call(dict(call))
            assert resolution.plan.structure()[0] == ("hip.small_m",)
            assert lookups == tunes == []
            monkeypatch.setenv("AITER_CONFIG_FMOE", "/no/such/table.csv")
            assert paths._unless_handed_back(a16w16.PATH, call) is a16w16.PATH
            monkeypatch.delenv("AITER_CONFIG_FMOE")
            assert a16w16.why_not(_small_m_call(token=5)) == a16w16.GFX1201_CK
    finally:
        tuned.clear_cache()


def test_a8w8_pt_runs_only_when_enabled(monkeypatch):
    from aiter.moev2 import envs, paths
    from aiter.moev2.migration import a8w8_pt, local

    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(paths, "get_gfx_runtime", lambda: "gfx950")
    fp8, i8 = _per_tensor_op_call(), _int_op_call(QuantType.per_Tensor, "i8")
    for selection, routed in (
        ("", (False, False)),
        ("a8w8_pt", (True, True)),
        ("on", (True, True)),
    ):
        monkeypatch.setenv(envs.AITER_MOEV2, selection)
        envs.reload()
        got = tuple(paths.route_to_v2(c, "op") is a8w8_pt.PATH for c in (fp8, i8))
        assert got == routed, selection
    monkeypatch.delenv(envs.AITER_MOEV2)
    envs.reload()


def test_claims_per_token_and_blockscale_fp8(monkeypatch):
    from aiter.moev2.migration import a8w8_blockscale, a8w8_ptok, local

    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx950")
    modules = _local_path_modules()
    for quant, owner in (
        (QuantType.per_Token, a8w8_ptok),
        (QuantType.per_1x128, a8w8_blockscale),
        (QuantType.per_128x128, a8w8_blockscale),  # remapped to per_1x128 by legacy
    ):
        call = _fp8_op_call(quant)
        assert [m.NAME for m in modules if m.claims(call)] == [owner.NAME], quant
        for activation in (ActivationType.Swiglu, ActivationType.GeluTanh):
            changed = {**call, "activation": activation.value}
            assert [m.NAME for m in modules if m.claims(changed)] == [owner.NAME]
        for change in (
            {"w1": torch.empty(4, 32, 64, dtype=torch.int8)},
            {"w1": torch.empty(4, 16, 64, dtype=dtypes.fp8)},  # g1u0
            {"activation": ActivationType.Situv2.value},
            {"quant_type_a": QuantType.per_Tensor.value},
            {"bias1": torch.empty(1)},
        ):
            assert not owner.claims({**call, **change}), (quant, change)
        for limit in (0, 0.0, float("inf"), 7.0):
            assert owner.claims({**call, "swiglu_limit": limit}), (quant, limit)
        gelu = {**call, "activation": ActivationType.Gelu.value, "swiglu_limit": 3.0}
        assert owner.why_not(gelu) is None, quant
        swiglu = {**gelu, "activation": ActivationType.Swiglu.value}
        assert owner.why_not(swiglu) is None, quant
        assert owner.claims({**call, "hidden_pad": 64}), quant


@pytest.mark.parametrize(
    "base", _LOCAL_PATHS + ("a8w8_pt_i8", "a8w8_ptok_i8", "a8w8_ptok_i4")
)
def test_claims_and_takes_agree_on_key_fields(monkeypatch, base):
    """A claimed call's key is taken by the same path, and only by it.

    Changes here are visible in the dispatch key; call-only checks (bias tensors,
    padding) are in `claims` alone.
    """
    from aiter.moev2.migration import local

    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(api, "get_gfx_runtime", lambda: "gfx950")
    call = _claimed_op_call(base)
    w1 = call["w1"]
    for change in (
        {},
        *({"quant_type": q.value} for q in QuantType.__members__.values()),
        {"w1": torch.empty(4, 16, w1.shape[2], dtype=w1.dtype)},  # g1u0
        {"activation": ActivationType.Gelu.value},
        {"activation": ActivationType.Swiglu.value},
        {"activation": ActivationType.Situv2.value},
        {"activation": ActivationType.Situv2.value, "quant_dtype_a": w1.dtype},
        {"activation": ActivationType.Swiglu.value, "quant_dtype_a": dtypes.bf16},
        {"activation": ActivationType.Swiglu.value, "quant_dtype_a": dtypes.fp8},
        {"activation": ActivationType.GeluTanh.value},
        {"quant_dtype_a": dtypes.bf16},
        {"activation": ActivationType.Relu2.value},
        {
            "activation": ActivationType.Relu2.value,
            "w1": torch.empty(4, 16, w1.shape[2], dtype=w1.dtype),
        },
        {"dtype": dtypes.fp16},
        {"swiglu_limit": 0.0},
        {"swiglu_limit": float("inf")},
        {"swiglu_limit": 7.0},
        {"activation": ActivationType.Gelu.value, "swiglu_limit": 3.0},
        {"activation": ActivationType.Swiglu.value, "swiglu_limit": 7.0},
        {"activation": ActivationType.Swiglu.value, "swiglu_limit": 3.0},
    ):
        changed = {**call, **change}
        problem = api.build_problem(changed, arch="gfx950", cu_num=256)
        # A `quant_dtype_a` equal to the policy's choice leaves the key as without it;
        # paths that refuse the argument then decline a key they take.
        default = {**changed, "quant_dtype_a": None}
        invisible = changed["quant_dtype_a"] is not None and problem == (
            api.build_problem(default, arch="gfx950", cu_num=256)
        )
        for path in _local_path_modules():
            if invisible:
                assert path.claims(default) == path.takes(problem), (path.NAME, change)
                assert path.takes(problem) or not path.claims(changed), path.NAME
            else:
                assert path.claims(changed) == path.takes(problem), (path.NAME, change)


def _default_resolve(monkeypatch, token, quant, inter_dim=256, arch="gfx950", **kw):
    from aiter.moev2.migration import a8w8_blockscale, a8w8_pt, a8w8_ptok

    _patch_lookup(monkeypatch, lambda problem: None)
    p = _problem(token=token, quant=quant, arch=arch, **kw)
    p = dataclasses.replace(p, shape=dataclasses.replace(p.shape, inter_dim=inter_dim))
    path = {QuantType.per_1x128: a8w8_blockscale, QuantType.per_Tensor: a8w8_pt}
    return resolver.resolve(p, path.get(quant, a8w8_ptok).SEGMENTS)


def test_int8_defaults_run_asm_stage1_and_int4_runs_ck(monkeypatch):
    asm = ("sort", "quant.a1", "asm.stage1", "quant.inter", "ck.gemm2")
    for quant in (QuantType.per_Tensor, QuantType.per_Token):
        res = _default_resolve(monkeypatch, 64, quant, fp8=dtypes.i8)
        assert res.plan.structure()[0] == asm, quant
        assert res.metadata.stage1.func.__name__ == "asm_stage1"
        assert res.metadata.block_m in (16, 32, 64, 128)
    # gfx942 runs 1-stage `fmoe` for per-token int8 above 32 tokens.
    res = _default_resolve(
        monkeypatch, 33, QuantType.per_Token, arch="gfx942", fp8=dtypes.i8
    )
    _assert_default_1stage(res)
    res = _default_resolve(
        monkeypatch, 32, QuantType.per_Token, arch="gfx942", fp8=dtypes.i8
    )
    assert res.plan.structure()[0] == asm
    res = _default_resolve(monkeypatch, 64, QuantType.per_Token, w=torch.uint32)
    assert res.plan.structure()[0][2] == "ck.gemm1"
    assert res.metadata.stage1.func.__name__ == "ck_moe_stage1"


def test_swiglu_and_gelutanh_defaults_run_two_stages_with_the_activation(
    monkeypatch,
):
    from aiter.moev2.migration import a8w8_blockscale, a8w8_pt, a8w8_ptok, a16w16

    _patch_lookup(monkeypatch, lambda problem: None)
    i8, fp8, bf16 = dtypes.i8, dtypes.fp8, dtypes.bf16
    # Legacy's heuristic: CK stage 1, ASM for int8 weights; no 1-stage kernel.
    cases = (
        (a8w8_pt, QuantType.per_Tensor, fp8, fp8, "ck_moe_stage1"),
        (a8w8_pt, QuantType.per_Tensor, i8, i8, "asm_stage1"),
        (a8w8_ptok, QuantType.per_Token, fp8, fp8, "ck_moe_stage1"),
        (a8w8_ptok, QuantType.per_Token, i8, i8, "asm_stage1"),
        (a8w8_ptok, QuantType.per_Token, fp8, torch.uint32, "ck_moe_stage1"),
        (a8w8_blockscale, QuantType.per_1x128, fp8, fp8, "ck_moe_stage1"),
        (a16w16, QuantType.No, bf16, bf16, "ck_moe_stage1"),
    )
    # 1x128 takes legacy's split-K at 1 token (14 at 7168/256, 256 experts, top-8).
    for activation in (ActivationType.Swiglu, ActivationType.GeluTanh):
        for path, quant, a, w, stage1 in cases:
            for token in (1, 16, 512):
                args = (token, 7168, 256, 256, 8, bf16, a, w, quant, True, activation)
                args += (False, 0, 0)
                p = MoeProblem.from_legacy_key(*args, arch="gfx950", cu_num=256)
                assert path.takes(p), (path.NAME, activation)
                metadata = resolver.resolve(p, path.SEGMENTS).metadata
                case = (path.NAME, activation, token)
                assert not metadata.run_1stage, case
                assert metadata.stage1.func.__name__ == stage1, case
                assert metadata.stage2.func.__name__ == "ck_moe_stage2_fwd", case
                ksplit = 14 if quant == QuantType.per_1x128 and token == 1 else 0
                assert metadata.ksplit == ksplit, case
                assert metadata.stage1.keywords["activation"] == activation
                assert metadata.stage2.keywords["activation"] == activation


def test_asm_int8_has_no_doweight_stage1_kernel():
    from aiter.moev2.segments.asm import AsmStage1

    doweight = {"doweight_stage1"}
    i8 = _problem(quant=QuantType.per_Token, fp8=dtypes.i8).with_features(add=doweight)
    fp8 = _problem(quant=QuantType.per_Token).with_features(add=doweight)
    assert "doweight_stage1" in AsmStage1().reject_reason(i8)
    assert AsmStage1().reject_reason(fp8) is None


def _assert_default_1stage(res, xbf16=False):
    """Legacy's default 1-stage metadata: `fused_moe_1stage` without a kernel name,
    BLOCK_SIZE_M, no split-K, no stage 2."""
    assert res.plan.structure()[0] == ("sort", "asm.fmoe_1stage")
    md = res.metadata
    assert md.stage1.func.__name__ == "fused_moe_1stage" and md.stage2 is None
    assert (md.run_1stage, md.block_m, md.ksplit, md.flat) == (True, 32, 0, 0)
    assert md.stage1.keywords["kernelName"] == ""
    assert md.stage1.keywords["xbf16"] is xbf16
    assert "run_1stage = True" in res.logs[0][1]
    assert res.logs[-1][1].startswith(
        f"[fused_moe] using 1stage{' xbf16' if xbf16 else ''} default for "
    )


def test_per_token_fp8_defaults_run_1stage_fmoe_in_its_region(monkeypatch):
    _assert_default_1stage(_default_resolve(monkeypatch, 17, QuantType.per_Token))
    res = _default_resolve(monkeypatch, 16, QuantType.per_Token, inter_dim=192)
    _assert_default_1stage(res)
    res = _default_resolve(monkeypatch, 16, QuantType.per_Token)
    assert res.plan.structure()[0] == (
        "sort", "quant.a1", "ck.gemm1", "quant.inter", "ck.gemm2"
    )  # fmt: skip
    assert (res.metadata.block_m, res.metadata.ksplit) == (32, 0)


# Without a 1-stage `fmoe` key, the int8 g1u0 keys have no plan at all; the bf16 ones
# reach the ranking (a whole-graph plan is feasible), which names legacy's CK branch.
_NO_G1U0_PLAN = (
    "no feasible plan",
    "ranking a16w16_g1u0[not fmoe_1stage]: CK 2-stage g1u0 is not ported",
)


def test_g1u0_keys_run_1stage_fmoe_where_legacy_does(monkeypatch):
    from aiter.moev2.migration import a8w8_ptok, a16w16

    _patch_lookup(monkeypatch, lambda problem: None)

    def g1u0(token, arch="gfx942", **kw):
        p = _problem(token=token, arch=arch, **kw)
        return dataclasses.replace(p, layout=dataclasses.replace(p.layout, g1u1=False))

    bf16 = {"quant": QuantType.No, "fp8": dtypes.bf16}
    int8 = {"quant": QuantType.per_Token, "fp8": dtypes.i8}
    for path, fmt, branch, one_stage, two_stage in (
        (a16w16, bf16, "CK 2-stage g1u0", 255, 256),
        (a8w8_ptok, int8, "ASM stage 1 + CK stage 2 g1u0", 33, 32),
    ):
        p = g1u0(one_stage, **fmt)
        assert path.takes(p)
        _assert_default_1stage(resolver.resolve(p, path.SEGMENTS))
        res = resolver.resolve(g1u0(two_stage, **fmt), path.SEGMENTS)
        assert res.declined.endswith(f": {branch} is not ported"), res.declined
        # gfx950 has no g1u0 key in fused_moe_1stage_dict: nothing runs g1u0 there.
        res = resolver.resolve(g1u0(one_stage, arch="gfx950", **fmt), path.SEGMENTS)
        assert res.declined in _NO_G1U0_PLAN, res.declined
    assert not a8w8_ptok.takes(g1u0(64, quant=QuantType.per_Token))


def test_blockscale_defaults_take_the_legacy_block_m_and_ksplit(monkeypatch):
    calls = []

    def has_kernel(*args):
        calls.append(args)
        return 0

    res = _default_resolve(monkeypatch, 1, QuantType.per_1x128)
    assert (res.metadata.block_m, res.metadata.ksplit) == (16, 14)
    _assert_default_1stage(_default_resolve(monkeypatch, 33, QuantType.per_1x128))
    monkeypatch.setenv("AITER_XBFLOAT16", "1")
    res = _default_resolve(monkeypatch, 33, QuantType.per_1x128)
    _assert_default_1stage(res, xbf16=True)
    res = _default_resolve(monkeypatch, 33, QuantType.per_1x128, arch="gfx942")
    _assert_default_1stage(res)  # xbf16 is gfx950 only
    monkeypatch.delenv("AITER_XBFLOAT16")

    import aiter

    monkeypatch.setattr(aiter, "fmoe_fp8_blockscale_g1u1_has_kernel", has_kernel)
    _default_resolve(monkeypatch, 16, QuantType.per_1x128)
    _default_resolve(monkeypatch, 33, QuantType.per_1x128, inter_dim=192)
    assert calls == []  # legacy asks the kernel table only past the shape checks
    res = _default_resolve(monkeypatch, 33, QuantType.per_1x128)
    assert calls == [(ActivationType.Silu.value, False, 32, 256, 7168)]
    assert res.plan.structure()[0][2] == "ck.gemm1"
    assert (res.metadata.block_m, res.metadata.ksplit) == (64, 0)


_FLYDSL_DEFAULT_STAGES = {
    "flydsl.gemm1",
    "flydsl.gemm2",
    "flydsl_fhmoe.gemm1",
    "flydsl_fhmoe.gemm2",
}


def test_only_ranked_segments_have_default_params():
    from aiter.moev2.migration import fhmoe
    from aiter.moev2.segments import ck_tile, mxfp4, whole_graph

    problems = (
        _problem(),
        _problem(quant=QuantType.per_1x128),
        _problem(fp8=dtypes.i8),
        _a4w4_problem(is_shuffled=True),
        _a4w4_problem(activation=ActivationType.Situv2, is_shuffled=True),
        _mx_problem(dtypes.fp8, dtypes.fp4x2, ActivationType.Swiglu),
        api.fhmoe_problem(_mxfp8_problem()),
    )
    modules = _local_path_modules() + [fhmoe]
    segments = {s.name: s for m in modules for s in m.SEGMENTS}
    tried = collections.Counter()
    for segment in segments.values():
        for p in problems:
            if not segment.accepts(p):
                continue
            params = segment.default_params(p)
            tried[segment.reach, params is None] += 1
            if segment.reach in ("tuned", "hibernating"):
                assert params is None, (segment.name, p)
            elif segment.name == "cktile.gemm1":
                branch = ck_tile.cktile_default_kernels(p)
                assert (params is None) == (branch is None), p
            elif segment.name == "impl.whole_graph":
                runs = whole_graph.flydsl_clamps_by_default(p)
                assert (params is None) == (not runs), p
            elif segment.name in _FLYDSL_DEFAULT_STAGES:
                if p.act_in.dtype == dtypes.bf16:
                    runs = mxfp4.flydsl_a16w4_runs(p)
                else:
                    runs = mxfp4.flydsl_mxfp4_runs(p)
                assert (params is None) == (not runs), (segment.name, p)
                tried["flydsl", runs] += 1
            else:
                assert params is not None, (segment.name, p)
    assert {"flydsl_fhmoe.gemm1", "flydsl_fhmoe.gemm2", "cktile.gemm1"} <= set(segments)
    assert tried["ranked", False] and tried["tuned", True]
    assert tried["flydsl", True] and tried["flydsl", False]


def test_a_default_plan_runs_its_stages_default_params(monkeypatch):
    p = _a4w4_problem(is_shuffled=True)
    res = _a4w4_resolve(monkeypatch, p)
    stage1 = res.plan.covering(ops.Op.GEMM1)
    stage2 = res.plan.starting(ops.Op.GEMM2)
    first = stage1.segment.default_params(p)
    assert first == Params(
        kernel="flydsl_moe1_afp4_wfp4_bf16_t32x128x256_w2",
        block_m=32,
        ksplit=-1,
        nt=True,
    )
    assert stage1.params.kernel == first.kernel
    assert stage2.segment.default_params(p).kernel == stage2.params.kernel
    assert stage2.params.kernel.startswith("flydsl_moe2_afp4_wfp4_bf16_t32x")
    assert (res.plan.params.block_m, res.plan.params.ksplit) == (32, -1)
    assert stage1.params.nt is stage2.params.nt is True
    assert res.logs[-1] == (logging.WARNING, stage1.segment.default_warning(p))
    assert "using heuristic FlyDSL fallback" in res.logs[-1][1]


def test_a_ranked_structure_without_default_params_is_declined(monkeypatch):
    from aiter.moev2.segments import ck

    monkeypatch.setattr(ck.CkGemm2, "default_params", lambda self, p: None)
    res = _default_resolve(monkeypatch, 64, QuantType.per_Tensor)
    assert res.plan is None
    assert res.declined.startswith("ranking ")
    assert ": ck.gemm2: no default params for " in res.declined


_ROW_1STAGE = {
    "block_m": 64,
    "ksplit": 0,
    "run_1stage": 1,
    "kernelName1": "_ZN5aiter47fmoe_bf16_blockscaleFp8_g1u1_vs_pf2_silu_32x128E",
    "kernelName2": float("nan"),
    "flat": 0.0,
    "xbf16": 0,
}


def _tuned_1stage(monkeypatch, row, **kw):
    from aiter.moev2.migration import a8w8_blockscale

    _patch_lookup(monkeypatch, lambda problem: row)
    p = _problem(quant=QuantType.per_1x128, **kw)
    return resolver.resolve(p, a8w8_blockscale.SEGMENTS)


def test_a_tuned_1stage_row_runs_fused_moe_1stage_as_legacy_builds_it(monkeypatch):
    res = _tuned_1stage(monkeypatch, _ROW_1STAGE)
    assert res.plan.structure()[0] == ("sort", "asm.fmoe_1stage")
    md = res.metadata
    assert md.stage1.func.__name__ == "fused_moe_1stage" and md.stage2 is None
    assert md.stage1.keywords["kernelName"] == _ROW_1STAGE["kernelName1"]
    assert md.stage1.keywords["xbf16"] is False and md.stage1.keywords["flat"] == 0
    assert (md.run_1stage, md.block_m, md.ksplit) == (1, 64, 0)
    assert res.logs[-1][1].startswith(
        f"[fused_moe] using 1stage (kernelName1={_ROW_1STAGE['kernelName1']!r}, "
        "kernelName2=nan) for "
    )
    for row, xbf16 in (
        ({**_ROW_1STAGE, "xbf16": 1}, True),
        # Without the column, legacy reads it from the kernel name.
        (
            {
                k: v
                for k, v in _ROW_1STAGE.items()
                if k != "xbf16" and k != "kernelName1"
            }
            | {"kernelName1": "_ZN5aiter47fmoe_bf16_blockscaleBf16_g1u1_vs_silu_1tgE"},
            True,
        ),
        ({**_ROW_1STAGE, "kernelName2": "Null"}, False),
    ):
        res = _tuned_1stage(monkeypatch, row)
        assert res.metadata.stage1.keywords["xbf16"] is xbf16, row
        assert ("1stage xbf16 (" in res.logs[-1][1]) is xbf16


def test_a_flat_1stage_row_runs_on_the_flat_pass_through(monkeypatch):
    for flat in (1.0, 2.0):
        res = _tuned_1stage(monkeypatch, {**_ROW_1STAGE, "flat": flat}, is_ep=True)
        assert res.plan.structure()[0] == ("sort.flat", "asm.fmoe_1stage")
        assert res.metadata.flat == int(flat)
        assert res.metadata.stage1.keywords["flat"] == int(flat)
    res = _tuned_1stage(monkeypatch, _ROW_1STAGE)
    assert res.plan.structure()[0] == ("sort", "asm.fmoe_1stage")


def test_only_the_1stage_fmoe_reads_the_flat_and_post_reduction_sorts():
    from aiter.moev2.migration import a4w4

    plans = resolver.feasible_plans(_a4w4_problem(), a4w4.SEGMENTS)[0]
    names = {tuple(s.name for s in plan) for plan in plans}
    for sort in ("sort.flat", "sort.post_reduce"):
        assert {n for n in names if sort in n} == {(sort, "asm.fmoe_1stage")}
    assert {n for n in names if "asm.fmoe_1stage" in n} == {
        ("sort", "asm.fmoe_1stage"),
        ("sort.flat", "asm.fmoe_1stage"),
        ("sort.post_reduce", "asm.fmoe_1stage"),
    }


def test_1stage_rows_outside_the_plain_form_go_back_to_legacy(monkeypatch):
    stage2 = "moe_ck2stages_gemm2_256x64x128x128_1x4_MulABScaleExpertWeightA8W8blkscale_v3_Nswizzle0_Quant4_MulRoutedWeight1_F8_F8_B16"
    res = _tuned_1stage(monkeypatch, {**_ROW_1STAGE, "kernelName2": stage2})
    assert res.declined.startswith("1-stage row with kernelName1=")


def test_1stage_rows_legacy_cannot_run_as_v2_does_go_back_to_legacy(monkeypatch):
    for row, reason in (
        ({**_ROW_1STAGE, "flat": float("nan")}, "1-stage row with flat=nan"),
        ({**_ROW_1STAGE, "flat": 4}, "1-stage row with flat=4"),
        ({**_ROW_1STAGE, "xbf16": float("nan")}, "1-stage row with xbf16=nan"),
        (
            {**_ROW_1STAGE, "flat": 3},
            f"no segment runs 1-stage {_ROW_1STAGE['kernelName1']} (post-reduction)",
        ),
        (
            {**_ROW_1STAGE, "kernelName1": ""},
            "1-stage row with kernelName1=None, kernelName2=nan",
        ),
    ):
        assert _tuned_1stage(monkeypatch, row).declined == reason, row


def test_a_1stage_row_of_the_twin_activation_is_retargeted(monkeypatch):
    from aiter.moev2.migration import a8w8_blockscale

    _patch_lookup(monkeypatch, lambda problem: _ROW_1STAGE)
    args, kw = _key(quant=QuantType.per_1x128)
    args = args[:10] + (ActivationType.Gelu,) + args[11:]
    p = MoeProblem.from_legacy_key(*args, **kw, arch="gfx950", cu_num=256)
    res = resolver.resolve(p, a8w8_blockscale.SEGMENTS)
    silu = _ROW_1STAGE["kernelName1"]
    gelu = silu.replace("_silu_", "_gelu_")
    message = (
        f"[fused_moe] 1-stage kernel {silu!r} is for a different activation; "
        f"using {gelu!r} for {ActivationType.Gelu}"
    )
    assert (logging.INFO, message) in res.logs
    assert res.metadata.stage1.keywords["kernelName"] == gelu
    assert f"(kernelName1={gelu!r}, " in res.logs[-1][1]


def test_a_1stage_row_is_discarded_for_a_silu_clamp(monkeypatch):
    row = {
        "block_m": 16,
        "ksplit": 0,
        "run_1stage": 1,
        "flat": 1,
        "kernelName1": "_ZN5aiter47fmoe_bf16_pertokenMXfp4_g1u1_flat_vs_silu_16x32E",
        "kernelName2": "",
    }
    res = _a4w4_resolve(monkeypatch, _a4w4_problem(token=1), row)
    assert res.plan.structure()[0] == ("sort.flat", "asm.fmoe_1stage")
    res = _a4w4_resolve(monkeypatch, _a4w4_problem(token=1, swiglu_limit=7.0), row)
    assert res.plan.source == "default"
    assert res.plan.covering(ops.Op.GEMM1).segment.name.startswith("flydsl.")
    discarded = [m for _, m in res.logs if "discarding tuned config" in m]
    assert len(discarded) == 1
    assert discarded[0].endswith(
        "its kernels cannot run silu clamped at 7; using default heuristics"
    )


@pytest.mark.parametrize(
    "kernel1, kept",
    [
        ("flydsl_moe1_afp4_wfp4_bf16_t32x32x256_w3_kb2_bnt0", False),
        ("flydsl_moe1_afp4_wfp4_bf16_t32x32x256_w3", True),
    ],
)
def test_a_split_k_flydsl_row_is_discarded_for_a_silu_clamp(monkeypatch, kernel1, kept):
    row = {
        "block_m": 32,
        "ksplit": 0,
        "run_1stage": 0,
        "kernelName1": kernel1,
        "kernelName2": "flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic_bnt2",
    }
    res = _a4w4_resolve(monkeypatch, _a4w4_problem(token=16, is_shuffled=True), row)
    assert res.plan.source == "tuned"
    p = _a4w4_problem(token=16, is_shuffled=True, swiglu_limit=7.0)
    res = _a4w4_resolve(monkeypatch, p, row)
    discarded = [m for _, m in res.logs if "discarding tuned config" in m]
    if kept:
        assert res.plan.source == "tuned" and not discarded
        return
    assert res.plan.source == "default"
    assert len(discarded) == 1
    assert discarded[0].endswith(
        "cannot run silu clamped at 7 (split-K); using default heuristics"
    ), discarded


@pytest.mark.parametrize(
    "kernel1, q_dtype_a2, kept",
    [
        ("flydsl_moe1_afp4_wfp4_bf16_t32x32x256_w3_kb2_bnt0_fp4", None, True),
        ("flydsl_moe1_afp4_wfp4_bf16_t32x32x256_w3_kb2_bnt0_fp4", "fp8", False),
        ("flydsl_moe1_afp4_wfp4_bf16_t32x32x256_w3_kb2_bnt0", None, True),
    ],
)
def test_a_split_k_layout_row_is_checked_with_the_output_it_launches(
    monkeypatch, kernel1, q_dtype_a2, kept
):
    """A FlyDSL stage 1 before a layout GEMM2 writes what the GEMM2 reads, after an
    fp8 GEMM2 input renames it: a split-K `_fp4` name then writes fp8 and activates
    after the reduction, unclamped; a plain name writing fp4 clamps."""
    row = {
        "block_m": 32,
        "ksplit": 0,
        "run_1stage": 0,
        "kernelName1": kernel1,
        "kernelName2": "flydsl_moe2_layout_afp4_wfp4_bf16_t32x128x256_atomic_nt_sbm32",
    }
    kwargs = {} if q_dtype_a2 is None else {"q_dtype_a2": dtypes.fp8}
    p = _a4w4_problem(token=16, is_shuffled=True, swiglu_limit=7.0, **kwargs)
    res = _a4w4_resolve(monkeypatch, p, row)
    discarded = [m for _, m in res.logs if "discarding tuned config" in m]
    if kept:
        assert res.plan.source == "tuned" and not discarded, (res.declined, discarded)
        assert res.plan.structure()[0][-1] == "flydsl_layout.gemm2"
        return
    assert res.plan.source == "default"
    assert len(discarded) == 1
    assert discarded[0].endswith(
        "cannot run silu clamped at 7 (split-K); using default heuristics"
    ), discarded
    p = _a4w4_problem(token=16, is_shuffled=True, **kwargs)
    res = _a4w4_resolve(monkeypatch, p, row)
    assert res.metadata.stage1.keywords["out_dtype"] == "fp8"


def test_a_1stage_plan_skips_the_lookup_after_the_sort(monkeypatch):
    from aiter.moev2.migration import a8w8_blockscale

    two_stage = {
        "block_m": 16,
        "ksplit": 0,
        "run_1stage": 0,
        "kernelName1": "_ZN5aiter59fmoe_stage1_bf16_pertokenFp8_blockscale_g1u1_16x256_2tg_pf3E",
        "kernelName2": "moe_ck2stages_gemm2_256x16x128x256_1x4_MulABScaleExpertWeightA8W8blkscale_v1_Nswizzle0_Quant4_MulRoutedWeight1_F8_F8_B16",
    }
    p = _problem(token=64, quant=QuantType.per_1x128)
    for first, declined in ((_ROW_1STAGE, False), (two_stage, True)):
        _patch_lookup(
            monkeypatch,
            lambda q, first=first: first if q.shape.m == 64 else {"kernelName1": 1},
        )
        tuned.clear_cache()
        reason = a8w8_blockscale.LOCAL.relookup_decline(p, 16)
        assert (reason is not None) is declined, reason
    tuned.clear_cache()


def test_the_sort_passes_through_the_flat_modes_only(monkeypatch):
    from aiter.moev2.segments import sort

    monkeypatch.setattr(sort, "_USE_CK_MOE_SORTING", False)
    monkeypatch.setattr(sort, "_USE_FLYDSL_MOE_SORTING", False)
    monkeypatch.setattr(sort, "_moe_sorting_impl", lambda *a, **k: "sorted")
    monkeypatch.setattr(
        sort, "_moe_prepare_unsorted_input", lambda *a: ("unsorted", a[4])
    )
    ids, weights = torch.zeros(2, 1, dtype=torch.int32), torch.zeros(2, 1)
    for flat, want in ((0, "sorted"), (1, "unsorted"), (2, "unsorted"), (3, "sorted")):
        got = sort.moe_sorting(
            ids, weights, 4, 8, torch.bfloat16, 32, None, "local", flat=flat
        )
        assert got == (want if want == "sorted" else (want, "local")), flat


def test_a_1stage_plan_runs_on_a_contiguous_input_and_sorts_in_the_row_mode(
    monkeypatch,
):
    from aiter.moev2 import hooks
    from aiter.moev2.execute.metadata import AsmMoeMode
    from aiter.moev2.migration import a4w4, local
    from aiter.moev2.segments import asm

    class Stop(Exception):
        pass

    def sort(topk_ids, topk_weights, num_experts, model_dim, moebuf_dtype, *args, **kw):
        modes.append(kw["flat"])
        empty = torch.empty(0, dtype=torch.int32)
        return empty, empty, empty, empty, kw["output"]

    def record_kernel(stage, call):
        inputs.append(call.args[0].is_contiguous())
        raise Stop

    row = {
        "block_m": 16,
        "ksplit": 0,
        "run_1stage": 1,
        "flat": 2,
        "kernelName1": "_ZN5aiter47fmoe_bf16_pertokenMXfp4_g1u1_emsort_silu_16x160E",
        "kernelName2": "",
    }
    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(local, "get_cu_num", lambda: 256)
    monkeypatch.setattr(asm, "get_gfx", lambda: "gfx950")
    _patch_lookup(monkeypatch, lambda problem: row)
    monkeypatch.setattr(hooks, "record_kernel", record_kernel)
    modes, inputs = [], []
    call = _a4w4_op_call()
    call["hidden_states"] = torch.empty(2, 128, dtype=dtypes.bf16)[:, :64]
    with hooks.set_sort_impl(sort), pytest.raises(Stop):
        a4w4.PATH.run(call)
    assert modes == [AsmMoeMode.EMSORT] and inputs == [True]


def test_a_1stage_row_for_another_activation_is_discarded(monkeypatch):
    monkeypatch.setattr(resolver, "_ASM_1STAGE_ACTIVATIONS", (ActivationType.Gelu,))
    res = _tuned_1stage(monkeypatch, _ROW_1STAGE)
    assert res.logs[0] == (
        logging.WARNING,
        (
            "[fused_moe] discarding 1-stage tuned config for unsupported activation "
            "ActivationType.Silu; using default heuristics"
        ),
    )
    assert res.plan.source == "default"


def test_the_bypass_ranks_a_problem_with_a_1stage_row(monkeypatch):
    monkeypatch.setenv("AITER_BYPASS_TUNE_CONFIG", "1")
    res = _tuned_1stage(monkeypatch, _ROW_1STAGE, token=16)
    assert res.plan.source == "override"
    assert res.plan.structure()[0][2] == "ck.gemm1"
    assert "(kernelName1='', kernelName2='')" in res.logs[-1][1]


def test_the_bypass_keeps_an_opus_rows_route_fields_where_legacy_does(monkeypatch):
    """Under AITER_BYPASS_TUNE_CONFIG legacy keeps a tuned row past its checks; one with
    an Opus a8w4 stage 2 gives its route bucket fields to the 1-stage, CK and ASM plans
    legacy builds without it, not to the CK-Tile or FlyDSL ones (todo 2.15)."""
    from moe_dispatch import arch_sim

    from aiter.jit.core import AITER_CONFIGS
    from aiter.moev2.migration import a8w4, a8w8_ptok
    from aiter.ops.flydsl.moe_common import GateMode

    fields = {
        "route_bucket": "decode",
        "expected_sorted_blocks": 12,
        "min_sorted_blocks": 8,
        "max_sorted_blocks": 16,
    }
    opus = {
        "kernelName1": "opus_moe1_afp8_wfp4_bf16_t128x256_gs_qgb2_fp8",
        "kernelName2": "opus_moe2_afp8_wfp4_fp8_t64x256x256_sbm128_rbn3072",
        "block_m": 128,
        "ksplit": 0,
        "run_1stage": 0,
        **fields,
    }
    ptok, _ = resolver.feasible_plans(
        _problem(token=16, quant=QuantType.per_Token), a8w8_ptok.SEGMENTS
    )
    interleaved = {"gate_mode": GateMode.INTERLEAVE, "gate_up_interleave": True}
    fp8_fp4, _ = resolver.feasible_plans(_a8w4_problem(**interleaved), a8w4.SEGMENTS)

    def structure(plans, name):
        return next(s for s in plans if name in [segment.name for segment in s])

    for name in ("asm.fmoe_1stage", "ck.gemm1", "asm.stage1"):
        assert resolver._bypassed_row_route(opus, structure(ptok, name)) == fields
    ck_row = {**opus, "kernelName2": _CK_BLOCKSCALE[1]}
    assert resolver._bypassed_row_route(ck_row, structure(ptok, "ck.gemm1")) == {}
    for name in ("cktile.gemm1", "flydsl.gemm1"):
        assert resolver._bypassed_row_route(opus, structure(fp8_fp4, name)) == {}
    # The a8w4 path's default under the bypass is the FlyDSL heuristic: as legacy, no
    # route fields.
    monkeypatch.setenv("AITER_BYPASS_TUNE_CONFIG", "1")
    assert AITER_CONFIGS.AITER_CONFIG_FMOE_FILE
    args = (2048, 7168, 512, 384, 6, dtypes.bf16, dtypes.fp8, dtypes.fp4x2)
    args += (QuantType.per_1x32, True, ActivationType.Silu, False, 0, 0)
    kwargs = {"is_shuffled": True, **interleaved}
    with arch_sim.simulated_arch("gfx950") as (gfx, cu_num):
        p = MoeProblem.from_legacy_key(*args, **kwargs, arch=gfx, cu_num=cu_num)
        # A converted table holds the route columns as cells (a user's legacy CSV
        # with them raises).
        rows = ({tuned.exact_key(p): opus}, {})
        monkeypatch.setattr(legacy, "cfg_2stages", rows)
        _v2_reads(monkeypatch, rows, raw=True)
        (ref, logs), (v2, v2_logs) = _legacy_and_v2(a8w4, args, kwargs)
    assert v2 is not None and (v2, v2_logs) == (ref, logs)
    assert "route_bucket" not in v2


def test_the_relookup_logs_a_1stage_choice(monkeypatch, caplog):
    from aiter.moev2.migration import a8w8_ptok

    _patch_lookup(monkeypatch, lambda problem: None)
    tuned.clear_cache()
    p = _problem(token=16, quant=QuantType.per_Token)
    # caplog listens on the root logger; aiter's logger does not propagate.
    monkeypatch.setattr(logging.getLogger("aiter"), "propagate", True)
    with caplog.at_level(logging.INFO, logger="aiter"):
        res = a8w8_ptok.LOCAL.relookup(p, 64, None)
    assert res.plan.structure()[0] == ("sort", "asm.fmoe_1stage")
    assert "[fused_moe] using 1stage default for" in caplog.text


def test_a_tuned_asm_blockscale_row_runs_the_packed_stage1(monkeypatch):
    from aiter.moev2.migration import a8w8_blockscale

    row = {
        "block_m": 16,
        "ksplit": 0,
        "run_1stage": 0,
        "kernelName1": "_ZN5aiter59fmoe_stage1_bf16_pertokenFp8_blockscale_g1u1_16x256_2tg_pf3E",
        "kernelName2": "moe_ck2stages_gemm2_256x16x128x256_1x4_MulABScaleExpertWeightA8W8blkscale_v1_Nswizzle0_Quant4_MulRoutedWeight1_F8_F8_B16",
    }
    _patch_lookup(monkeypatch, lambda problem: row)
    res = resolver.resolve(
        _problem(quant=QuantType.per_1x128), a8w8_blockscale.SEGMENTS
    )
    assert res.plan.structure()[0] == (
        "sort", "quant.a1_transposed", "asm.stage1_1x128", "ck.gemm2"
    )  # fmt: skip
    assert res.plan.boundaries[1].scales == "transposed"
    assert res.metadata.stage1.func.__name__ == "asm_stage1"


def test_the_packed_stage1_buffer_splits_like_legacy():
    from aiter.moev2.segments.asm import AsmStage1Blockscale as S

    token, topk, inter, model = 5, 8, 256, 512
    a1 = torch.empty(token, model, dtype=dtypes.fp8)
    a1_scale = torch.empty(model // 128, token, dtype=torch.float32)
    a2 = S.out_buffer(a1, a1_scale, token, topk, inter, dtypes.fp8)
    assert a2.shape == (token + (token * 4 + 127) // 128, topk, inter)
    out, scale = S.split_out(a2, a1, a1_scale, token, topk, inter)
    assert out.shape == (token, topk, inter) and out.data_ptr() == a2.data_ptr()
    assert scale.dtype == torch.float32 and scale.shape == (token, topk * inter // 128)
    assert scale.data_ptr() == a2[token:].data_ptr()


def test_g1u0_has_no_ck_plan():
    """CK stage 1 always splits w1 into gate and up; g1u0 calls outside the 1-stage
    `fmoe` keys stay on legacy."""
    from aiter.moev2.migration import a8w8_pt, a16w16

    p = _problem(quant=QuantType.No, fp8=dtypes.bf16)
    assert resolver.resolve(p, a16w16.SEGMENTS).plan is not None
    g1u0 = dataclasses.replace(p, layout=dataclasses.replace(p.layout, g1u1=False))
    assert a16w16.takes(g1u0)
    res = resolver.resolve(g1u0, a16w16.SEGMENTS)
    assert res.plan is None and res.declined in _NO_G1U0_PLAN, res.declined
    plans = resolver.feasible_plans(g1u0, a16w16.SEGMENTS)[0]
    assert all(s.name != "ck.gemm1" for plan in plans for s in plan)
    fp8 = _problem()
    assert a8w8_pt.takes(fp8)
    assert not a8w8_pt.takes(
        dataclasses.replace(fp8, layout=dataclasses.replace(fp8.layout, g1u1=False))
    )


def test_tuned_cache_clear_also_resets_path_caches():
    for path in _local_path_modules():
        local = path.LOCAL
        caches = (local.peek, local.dispatch, local.resolve, local.relookup)
        assert all(cache in tuned._CACHES for cache in caches)


def test_v2_does_not_read_the_legacy_table_and_resets_with_it(monkeypatch):
    from aiter.moev2.dispatch import tuned_table
    from aiter.moev2.migration import a8w8_pt

    p = _problem()
    before = tuned_table.lookup(p)
    row = {"kernelName1": "x", "kernelName2": "y", "block_m": 64, "ksplit": 0}
    monkeypatch.setattr(legacy, "cfg_2stages", ({tuned.exact_key(p): row}, {}))
    tuned.clear_cache()
    assert tuned_table.lookup(p) == before
    a8w8_pt.LOCAL.resolve(p, False, None)
    assert a8w8_pt.LOCAL.resolve.cache_info().currsize == 1
    legacy.get_2stage_cfgs.cache_clear()
    assert a8w8_pt.LOCAL.resolve.cache_info().currsize == 0


def _blockscale_gfx942_key(token, **kwargs):
    args = (token, 6144, 768, 128, 4, dtypes.bf16, dtypes.fp8, dtypes.fp8)
    args += (QuantType.per_1x128, True, ActivationType.Silu, False, 0, 0)
    return args, kwargs


@pytest.mark.parametrize(
    "kwargs, plan",
    [
        ({}, "impl.whole_graph"),
        # Legacy falls back to the CK pair the row replaced, kept in its table.
        ({"is_ep": True}, "sort | quant.a1 | ck.gemm1 | quant.inter | ck.gemm2"),
        ({"is_shuffled": False}, "sort | quant.a1 | ck.gemm1 | quant.inter | ck.gemm2"),
    ],
)
def test_a_gfx942_blockscale_flydsl_row_runs_or_falls_back_as_legacy(kwargs, plan):
    from moe_dispatch import arch_sim

    from aiter.moev2.migration import a8w8_blockscale

    with arch_sim.simulated_arch("gfx942") as (gfx, cu_num):
        args, kw = _blockscale_gfx942_key(64, **kwargs)
        p = MoeProblem.from_legacy_key(*args, **kw, arch=gfx, cu_num=cu_num)
        assert a8w8_blockscale.takes(p)
        res = resolver.resolve(p, a8w8_blockscale.SEGMENTS)
        assert res.plan is not None, res.declined
        assert " | ".join(c.segment.name for c in res.plan.segments) == plan
        legacy.get_2stage_cfgs.cache_clear()
        ref = legacy.get_2stage_cfgs(*args, **kw)
        assert res.metadata.block_m == ref.block_m
        assert (res.metadata.full_impl is None) == (ref.full_impl is None)
        if ref.full_impl is None:
            names = (
                ref.stage1.keywords["kernelName"],
                ref.stage2.keywords["kernelName"],
            )
            assert names == tuple(c.params.kernel for c in res.plan.segments[2:5:2])
        if "is_shuffled" in kwargs:
            assert "the CK block-scale pair (block_m=16)" in str(res.logs)


@pytest.mark.parametrize("runs", [True, False], ids=["16-row", "kept"])
def test_a_gfx942_blockscale_prefill_row_takes_the_16_row_pipeline_as_legacy(
    monkeypatch, runs
):
    """With a row count (`num_local_tokens`), a 32/64-row prefill row runs the 16-row
    pipeline where `config_runs` says that pipeline runs the call, and keeps its own
    config elsewhere (#9553)."""
    from moe_dispatch import arch_sim

    import aiter.ops.flydsl.fused_moe_gfx942 as gfx942
    from aiter.moev2.migration import a8w8_blockscale

    config = next(
        c
        for c in gfx942.get_tune_space()
        if gfx942.row_config(f"impl__flydsl_gfx942__{c}").use_prefill
        and gfx942.row_config(f"impl__flydsl_gfx942__{c}").BLOCK_M > 16
    )
    asked = []

    def config_runs(*args):
        asked.append(args)
        return runs

    monkeypatch.setattr(gfx942, "config_runs", config_runs)
    with arch_sim.simulated_arch("gfx942") as (gfx, cu_num):
        args, kw = _blockscale_gfx942_key(256, has_num_local_tokens=True)
        p = MoeProblem.from_legacy_key(*args, **kw, arch=gfx, cu_num=cu_num)
        name = f"impl__flydsl_gfx942__{config}"
        block_m = gfx942.row_config(name).BLOCK_M
        row = {"kernelName1": name, "kernelName2": "", "block_m": block_m}
        row |= {"ksplit": 0, "run_1stage": 0}
        _both_read(monkeypatch, ({tuned.exact_key(p): row}, {}))
        legacy.get_2stage_cfgs.cache_clear()
        ref = legacy.get_2stage_cfgs(*args, **kw)
        legacy_asked, asked[:] = list(asked), []
        res = resolver.resolve(p, a8w8_blockscale.SEGMENTS)
    assert res.plan.structure()[0] == ("impl.whole_graph",)
    assert (
        asked
        == legacy_asked
        == [
            (
                gfx942.BLOCK_SCALE_SORTED_CONFIG,
                256,
                6144,
                768,
                128,
                4,
                QuantType.per_1x128,
            )
        ]
    )
    expected = gfx942.BLOCK_SCALE_SORTED_CONFIG if runs else config
    assert res.plan.segments[0].params["kernel"] == f"impl__flydsl_gfx942__{expected}"
    assert res.metadata.block_m == ref.block_m == (16 if runs else block_m)


def test_a_gfx950_bf16_flydsl_row_runs_on_the_flydsl_segments():
    from moe_dispatch import arch_sim

    from aiter.moev2.migration import a16w16

    with arch_sim.simulated_arch("gfx950") as (gfx, cu_num):
        args = (8, 2048, 512, 257, 9, dtypes.bf16, dtypes.bf16, dtypes.bf16)
        args += (QuantType.No, True, ActivationType.Silu, False, 0, 0)
        p = MoeProblem.from_legacy_key(*args, arch=gfx, cu_num=cu_num)
        res = resolver.resolve(p, a16w16.SEGMENTS)
        assert res.plan is not None, res.declined
        names = [c.segment.name for c in res.plan.segments]
        assert names == [
            "sort",
            "quant.a1",
            "flydsl.gemm1",
            "quant.inter",
            "flydsl.gemm2",
        ]
        legacy.get_2stage_cfgs.cache_clear()
        ref = legacy.get_2stage_cfgs(*args)
        assert res.metadata.block_m == ref.block_m


@pytest.mark.parametrize(
    "m, change, whole",
    [
        (1, {}, "16_16_16_False:default:0"),
        (2, {}, "16_16_16_False_True:default:0"),
        (64, {}, "16_128_64_False:default:0"),
        (512, {}, "64_128_128_True:default:0"),
        (64, {"inter_dim": 256}, None),
        (64, {"doweight": True}, None),
        (64, {"opus_weights_shuffled": False}, None),
        (64, {"arch": "gfx950"}, None),
        # Where the backend would refuse the call: a shape its config does not run,
        # or a caller's block size other than the config's.
        (64, {"model_dim": 2176}, None),
        (512, {"model_dim": 2176}, None),
        (64, {"block_size_M": 64}, None),
        (64, {"block_size_M": 16}, "16_128_64_False:default:0"),
        # It converts no output dtype.
        (64, {"dtype": "fp16"}, None),
        # Its M64 FP8 Down holds 64 rows of the whole inter_dim in the 64 KiB LDS.
        (512, {"inter_dim": 1088}, None),
        # It reads gate and up separated.
        (64, {"gate_up_interleave": True}, None),
        (64, {"gate_up_interleave": False}, "16_128_64_False:default:0"),
    ],
)
def test_a_per_token_clamp_ck_cannot_apply_runs_legacys_default_whole_graph(
    m, change, whole
):
    """gfx942 per-token FP8 SiLU clamped where CK's clamping stage 1 cannot (inter_dim
    not a multiple of 128): the ranking runs legacy's default FlyDSL whole graph, the
    config of the token count, logged as legacy does (no "run_1stage" line); outside
    legacy's conditions it does not."""
    from moe_dispatch import arch_sim

    from aiter.moev2.migration import a8w8_ptok

    change = dict(change)
    arch = change.pop("arch", "gfx942")
    inter_dim = change.pop("inter_dim", 192)
    model_dim = change.pop("model_dim", 4096)
    doweight = change.pop("doweight", False)
    dtype = change.pop("dtype", "bf16")
    with arch_sim.simulated_arch(arch) as (gfx, cu_num):
        dtype = getattr(dtypes, dtype)
        args = (m, model_dim, inter_dim, 64, 8, dtype, dtypes.fp8, dtypes.fp8)
        args += (QuantType.per_Token, True, ActivationType.Silu, doweight, 0, 0)
        kwargs = {"is_shuffled": True, "swiglu_limit": 3.0, **change}
        p = MoeProblem.from_legacy_key(*args, **kwargs, arch=gfx, cu_num=cu_num)
        res = resolver.resolve(p, a8w8_ptok.SEGMENTS)
    if whole is None:
        assert (
            res.plan is None or res.plan.segments[0].segment.name != "impl.whole_graph"
        )
        return
    name = f"impl__flydsl_gfx942__{whole}"
    assert res.metadata.full_impl.config == whole
    assert res.plan.source == "default"
    assert [line for _, line in res.logs][-1].startswith(f"[fused_moe] using {name!r}")
    assert not any(line.startswith("run_1stage") for _, line in res.logs)


def test_a_bf16_clamp_on_partly_shuffled_weights_has_no_flydsl_default():
    """The a16w16 FlyDSL kernels read w1 and w2 both preshuffled, and neither launch
    shuffles one left row-major: a clamp CK does not apply, on weights only partly
    shuffled, is declined (legacy's a16wmix reroute also needs both)."""
    from moe_dispatch import arch_sim

    from aiter.moev2.migration import a16w16

    args = (64, 2048, 256, 8, 2, dtypes.bf16, dtypes.bf16, dtypes.bf16, QuantType.No)
    args += (True, ActivationType.Silu, False, 0, 0)
    with arch_sim.simulated_arch("gfx950") as (gfx, cu_num):
        for mixed in (False, True):
            kwargs = {"is_shuffled": True, "swiglu_limit": 3.0}
            if mixed:
                kwargs["opus_weights_shuffled"] = False
            p = MoeProblem.from_legacy_key(*args, **kwargs, arch=gfx, cu_num=cu_num)
            assert p.any_shuffled and p.fully_shuffled is not mixed
            res = resolver.resolve(p, a16w16.SEGMENTS)
            if not mixed:
                assert res.plan.structure()[0][2] == "flydsl.gemm1"
                continue
            assert res.plan is None
            assert "flydsl.gemm1, flydsl.gemm2: no default params for " in res.declined


@pytest.mark.parametrize("activation", [ActivationType.Silu, ActivationType.Swiglu])
def test_a_bf16_clamp_ck_does_not_apply_runs_on_flydsl(activation):
    """CK applies Swiglu's built-in 7.0 and no SiLU clamp, so a bf16 SiLU clamp or
    another Swiglu one (inf: none) runs on FlyDSL: its untuned kernels of the token
    tier (those of legacy's a16wmix reroute) in place of the CK default or a tuned CK
    row, which is discarded with a warning; a FlyDSL row keeps its kernels."""
    from moe_dispatch import arch_sim

    from aiter.moev2.migration import a16w16

    limits = (3.0, math.inf) if activation == ActivationType.Swiglu else (3.0,)
    with arch_sim.simulated_arch("gfx950") as (gfx, cu_num):
        # Untuned, a tuned CK row (Silu; untuned for Swiglu), a tuned FlyDSL row.
        for shape, ck_row in (
            ((8, 7168, 256, 256, 8), False),
            ((64, 4096, 384, 128, 8), activation == ActivationType.Silu),
            ((8, 2048, 512, 257, 9), False),
        ):
            args = (*shape, dtypes.bf16, dtypes.bf16, dtypes.bf16, QuantType.No, True)
            args += (activation, False, 0, 0)
            legacy.get_2stage_cfgs.cache_clear()
            ref = legacy.get_2stage_cfgs(*args, swiglu_limit=3.0)
            for limit in limits:
                p = MoeProblem.from_legacy_key(
                    *args, arch=gfx, cu_num=cu_num, swiglu_limit=limit
                )
                res = resolver.resolve(p, a16w16.SEGMENTS)
                assert res.plan is not None, (shape, limit, res.declined)
                names = [c.segment.name for c in res.plan.segments]
                assert names[2] == "flydsl.gemm1", (shape, limit, names)
                for got, want in (
                    (res.metadata.stage1, ref.stage1),
                    (res.metadata.stage2, ref.stage2),
                ):
                    assert got.keywords["kernelName"] == want.keywords["kernelName"]
                assert res.metadata.block_m == ref.block_m, (shape, limit)
                discarded = [m for _, m in res.logs if "discarding tuned config" in m]
                assert bool(discarded) == ck_row, (shape, limit, discarded)


@pytest.mark.parametrize(
    "quant", [QuantType.per_Tensor, QuantType.per_Token, QuantType.per_1x128]
)
def test_an_8bit_swiglu_clamp_ck_does_not_apply_is_declined(monkeypatch, quant):
    """CK and ASM apply Swiglu's built-in 7.0 only; legacy runs them for any limit
    (a legacy bug), v2 declines another one (inf: none) where no kernel applies it."""
    from aiter.moev2.migration import a8w8_blockscale, a8w8_pt, a8w8_ptok

    _patch_lookup(monkeypatch, lambda problem: None)
    path = {QuantType.per_1x128: a8w8_blockscale, QuantType.per_Tensor: a8w8_pt}
    args = (64, 7168, 256, 256, 8, dtypes.bf16, dtypes.fp8, dtypes.fp8, quant, True)
    args += (ActivationType.Swiglu, False, 0, 0)
    for limit in (None, 0.0, 7.0, 3.0, math.inf):
        p = MoeProblem.from_legacy_key(
            *args, arch="gfx950", cu_num=256, swiglu_limit=limit
        )
        res = resolver.resolve(p, path.get(quant, a8w8_ptok).SEGMENTS)
        if limit in (3.0, math.inf):
            assert res.plan is None, (limit, res.plan.structure())
        else:
            assert res.plan is not None, (limit, res.declined)


@pytest.mark.parametrize(
    "quant", [QuantType.per_Tensor, QuantType.per_Token, QuantType.per_1x128]
)
def test_a_gfx942_fp8_swiglu_clamp_runs_on_the_whole_graph(monkeypatch, quant):
    """The gfx942 FlyDSL whole graph applies the Swiglu clamps CK and ASM do not, also
    with stage-1 routing weights: its default config for the token count (the prefill
    pipeline for per_1x128, whose decode kernels run no Swiglu), where it runs the
    shape."""
    from moe_dispatch import arch_sim

    from aiter.moev2.migration import a8w8_blockscale, a8w8_pt, a8w8_ptok

    _patch_lookup(monkeypatch, lambda problem: None)
    path = {QuantType.per_1x128: a8w8_blockscale, QuantType.per_Tensor: a8w8_pt}
    fnuz = torch.float8_e4m3fnuz

    def resolve(token, limit, model_dim=7168, doweight=False, inter_dim=256, **kwargs):
        args = (token, model_dim, inter_dim, 256, 8, dtypes.bf16, fnuz, fnuz, quant)
        args += (True,)
        args += (ActivationType.Swiglu, doweight, 0, 0)
        p = MoeProblem.from_legacy_key(
            *args, arch=gfx, cu_num=cu_num, swiglu_limit=limit, **kwargs
        )
        return resolver.resolve(p, path.get(quant, a8w8_ptok).SEGMENTS)

    prefill = "impl__flydsl_gfx942__64_128_128_True:default:0"
    with arch_sim.simulated_arch("gfx942") as (gfx, cu_num):
        for token, config in ((2, "16_16_16_False_True"), (64, "16_128_64_False")):
            for limit in (3.0, math.inf):
                res = resolve(token, limit)
                assert [c.segment.name for c in res.plan.segments] == [
                    "impl.whole_graph"
                ]
                kernel = res.plan.segments[0].params.kernel
                if quant == QuantType.per_1x128:
                    assert kernel == prefill, (token, limit)
                else:
                    assert kernel == f"impl__flydsl_gfx942__{config}:default:0"
            assert resolve(token, 7.0).plan.structure()[0][2] == "ck.gemm1"
        res = resolve(64, 3.0, doweight=True)
        assert [c.segment.name for c in res.plan.segments] == ["impl.whole_graph"]
        # Its kernels tile model_dim by 256.
        res = resolve(64, 3.0, model_dim=2176)
        assert res.plan is None
        assert ": impl.whole_graph: no default params for " in res.declined
        # The backend runs the caller's block size, which must be the config's, but
        # for per_1x128, whose row block is internal to it.
        res = resolve(64, 3.0, block_size_M=32)
        if quant == QuantType.per_1x128:
            assert res.plan.segments[0].params.kernel == prefill
        else:
            assert res.plan is None
            assert ": impl.whole_graph: no default params for " in res.declined
            res = resolve(64, 3.0, block_size_M=16)
            assert [c.segment.name for c in res.plan.segments] == ["impl.whole_graph"]
        # It reads gate and up separated: not w1 tagged interleaved.
        res = resolve(512, 3.0, model_dim=4096, gate_up_interleave=True)
        assert res.plan is None, res.plan.structure()
        res = resolve(512, 3.0, model_dim=4096, gate_up_interleave=False)
        assert [c.segment.name for c in res.plan.segments] == ["impl.whole_graph"]
        # Its M64 FP8 Down holds 64 rows of the whole inter_dim in the 64 KiB LDS.
        res = resolve(512, 3.0, inter_dim=2048)
        assert res.plan is None
        assert ": impl.whole_graph: no default params for " in res.declined
        res = resolve(512, 3.0, inter_dim=1024)
        assert [c.segment.name for c in res.plan.segments] == ["impl.whole_graph"]


@pytest.mark.parametrize(
    "change",
    [
        {"doweight": True},
        {"has_stage1_bias": True},
        {"is_shuffled": False},
        {"dtype": dtypes.fp16},
        {"model_dim": 2176},
    ],
    ids=["doweight_stage1", "bias", "unshuffled", "fp16_output", "model_dim_2176"],
)
def test_an_unclamped_a16w4_swiglu_runs_no_flydsl_default_that_cannot_run_it(
    monkeypatch, change
):
    """CK-Tile applies Swiglu's 7.0, so an unclamped a16w4 Swiglu falls back to the
    FlyDSL a16w4 kernels, which apply neither stage-1 routing weights nor bias, read
    preshuffled weights only, write bf16, and tile model_dim by 256 under their
    default names: a call needing more is declined."""

    def resolve(limit, doweight=False, dtype=dtypes.bf16, model_dim=2048, **kwargs):
        args = (64, model_dim, 256, 8, 2, dtype, dtypes.bf16, dtypes.fp4x2)
        args += (QuantType.per_1x32, True, ActivationType.Swiglu, doweight, 0, 0)
        kwargs = {"is_shuffled": True, **kwargs}
        p = MoeProblem.from_legacy_key(
            *args, **kwargs, arch="gfx950", cu_num=256, swiglu_limit=limit
        )
        return _a16w4_resolve(monkeypatch, p)

    res = resolve(math.inf)
    assert res.plan.structure()[0][2] == "flydsl.gemm1"
    if "doweight" in change:
        # CK-Tile faults with doweight_stage1 on legacy (todo 5.5): no segment takes it.
        assert resolve(None, **change).declined == "no feasible plan"
        assert resolve(math.inf, **change).declined == "no feasible plan"
        return
    assert resolve(None, **change).plan.structure()[0][2] == "cktile.gemm1"
    res = resolve(math.inf, **change)
    assert res.plan is None
    assert "flydsl.gemm1, flydsl.gemm2: no default params for " in res.declined


@pytest.mark.parametrize("quant", [QuantType.per_Tensor, QuantType.per_Token])
def test_an_empty_kernel_name1_on_int8_weights_is_declined(monkeypatch, quant):
    from moe_dispatch import arch_sim

    from aiter.moev2.migration import a8w8_pt, a8w8_ptok

    path = a8w8_pt if quant == QuantType.per_Tensor else a8w8_ptok
    row = {"kernelName1": "", "kernelName2": "", "block_m": 48, "ksplit": 0}
    with arch_sim.simulated_arch("gfx942") as (gfx, cu_num):
        # Bypassing the row, legacy and v2 run the same default plan.
        for w, bypass, legacy_stage1, v2_stage1 in (
            (dtypes.i8, "0", "asm_stage1", None),
            (dtypes.i8, "1", None, "legacy"),
            (dtypes.fp8, "0", "ck_moe_stage1", "ck_moe_stage1"),
        ):
            monkeypatch.setenv("AITER_BYPASS_TUNE_CONFIG", bypass)
            args, kwargs = _key(quant=quant, fp8=w, w=w)
            p = MoeProblem.from_legacy_key(*args, **kwargs, arch=gfx, cu_num=cu_num)
            _both_read(monkeypatch, ({tuned.exact_key(p): row}, {}))
            legacy.get_2stage_cfgs.cache_clear()
            ref = legacy.get_2stage_cfgs(*args)
            assert legacy_stage1 in (None, ref.stage1.func.__name__)
            v2 = path.LOCAL.dispatch_record(args, kwargs)
            if v2_stage1 == "legacy":
                v2_stage1 = ref.stage1.func.__name__
            assert (v2 and v2.stage1.func.__name__) == v2_stage1, (w, bypass)
            assert v2 is None or v2.block_m == ref.block_m


def test_v2_prefers_the_row_keyed_on_the_call_pad(monkeypatch):
    from aiter.moev2.dispatch import tuned_table
    from aiter.moev2.dispatch.tuned import _ACT_TYPE_DISABLED_KEY

    args, kw = _key()
    p = MoeProblem.from_legacy_key(*args[:-1], 32, **kw, arch="gfx950", cu_num=256)
    key = tuned.exact_key(p)
    row = {"kernelName1": "", "kernelName2": "", "block_m": 64, "ksplit": 0}
    padded_row = dict(row, block_m=32)
    _v2_reads(monkeypatch, ({key: row}, {}), raw=True)
    found = tuned_table.lookup(p)
    assert (found.cells, found.pad) == (row, 0)
    _v2_reads(monkeypatch, ({key: row, key + (32,): padded_row}, {}), raw=True)
    found = tuned_table.lookup(p)
    assert (found.cells, found.tier, found.exact, found.pad) == (
        padded_row,
        p.shape.m,
        True,
        32,
    )
    # A call with another pad, or none, does not read the row keyed on 32.
    for pad in (0, 64):
        other = MoeProblem.from_legacy_key(
            *args[:-1], pad, **kw, arch="gfx950", cu_num=256
        )
        assert tuned_table.lookup(other).cells == row
    # A padded row of another activation comes before the call's unpadded row, and
    # is not exact.
    any_act = key[:7] + (_ACT_TYPE_DISABLED_KEY,) + key[8:] + (32,)
    _v2_reads(monkeypatch, ({key: row}, {any_act: padded_row}), raw=True)
    found = tuned_table.lookup(p)
    assert (found.cells, found.exact, found.pad) == (padded_row, False, 32)


def test_the_log_only_relookup_runs_after_the_sort(monkeypatch, caplog):
    from aiter.moev2 import hooks
    from aiter.moev2.migration import a8w8_pt, local
    from aiter.moev2.segments.quant import QuantA1

    class Stop(Exception):
        pass

    def stop(*args, **kwargs):
        raise Stop

    def sort(topk_ids, topk_weights, num_experts, model_dim, moebuf_dtype, *args, **kw):
        seen.append(caplog.text.count(line))
        if len(seen) == 1:
            raise Stop
        empty = torch.empty(0, dtype=torch.int32)
        out = torch.empty(topk_ids.shape[0], model_dim, dtype=moebuf_dtype)
        return empty, empty, empty, empty, out

    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(local, "get_cu_num", lambda: 256)
    _patch_lookup(monkeypatch, lambda problem: None)
    monkeypatch.setattr(QuantA1, "run", stop)
    # caplog listens on the root logger; aiter's logger does not propagate.
    monkeypatch.setattr(logging.getLogger("aiter"), "propagate", True)
    line, seen = "[fused_moe] using 2stage default", []
    with caplog.at_level(logging.INFO, logger="aiter"), hooks.set_sort_impl(sort):
        # Legacy logs the lookup once before sorting and once more after it.
        for _ in range(2):
            with pytest.raises(Stop):
                a8w8_pt.PATH.run(_per_tensor_op_call())
    assert seen == [1, 1] and caplog.text.count(line) == 2


def test_the_relookup_buckets_the_hidden_states_rows(monkeypatch):
    from aiter.moev2 import hooks
    from aiter.moev2.migration import a8w8_pt, local
    from aiter.moev2.segments.quant import QuantA1

    class Stop(Exception):
        pass

    def stop(*args, **kwargs):
        raise Stop

    def sort(topk_ids, topk_weights, num_experts, model_dim, moebuf_dtype, *args, **kw):
        empty = torch.empty(0, dtype=torch.int32)
        out = torch.empty(topk_ids.shape[0], model_dim, dtype=moebuf_dtype)
        return empty, empty, empty, empty, out

    tokens = []

    def lookup(problem):
        tokens.append(problem.shape.m)

    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(local, "get_cu_num", lambda: 256)
    _patch_lookup(monkeypatch, lookup)
    monkeypatch.setattr(QuantA1, "run", stop)
    call = _per_tensor_op_call()
    call["hidden_states"] = torch.empty(3, 64, dtype=dtypes.bf16)
    # fused_moe_2stages buckets hidden_states.shape[0]; the first lookup, topk_ids rows.
    with hooks.set_sort_impl(sort), pytest.raises(Stop):
        a8w8_pt.PATH.run(call)
    assert tokens == [2, 4]


_CK_ROW = {
    "kernelName1": "moe_ck2stages_gemm1_256x32x64x128_1x4_MulABScale_v1_Nswizzle0_Quant1_MulRoutedWeight1_silu_F8_F8_B16",
    "kernelName2": "moe_ck2stages_gemm2_256x32x64x128_1x4_MulABScaleExpertWeight_v1_Nswizzle0_Quant1_MulRoutedWeight0_F8_F8_B16",
    "block_m": 32,
    "ksplit": 0,
}


def _sort_not_reached(*args, **kwargs):
    raise AssertionError("v2 ran a call legacy runs differently")


def _relookup_test_call(monkeypatch, row):
    """A call with `a1_scale` whose second lookup (no activation scales) finds `row`."""
    from aiter.moev2.migration import local

    def lookup(problem):
        return None if "act_scales" in problem.features else row

    _patch_lookup(monkeypatch, lookup)
    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(local, "get_cu_num", lambda: 256)
    call = _per_tensor_op_call()
    call["a1_scale"] = torch.ones(1, dtype=torch.float32)
    return call


def test_a_relookup_that_selects_another_plan_still_runs_the_first(monkeypatch):
    from aiter.moev2 import hooks
    from aiter.moev2.migration import a8w8_pt

    class Sorted(Exception):
        pass

    def sort(*args, **kwargs):
        raise Sorted

    # Legacy's _metadata_transform runs the first lookup's plan whatever the second finds.
    call = _relookup_test_call(monkeypatch, _CK_ROW)
    args, kwargs = _key(has_activation_scales=True)
    assert (
        a8w8_pt.LOCAL.dispatch_record(args, kwargs).stage1.keywords["kernelName"] == ""
    )
    with hooks.set_sort_impl(sort), pytest.raises(Sorted):
        a8w8_pt.PATH.run(call)


def test_a_call_whose_relookup_v2_declines_is_declined(monkeypatch):
    from moe_dispatch.differential import captured_logs

    from aiter.moev2 import hooks, paths
    from aiter.moev2.migration import a8w8_pt

    call = _relookup_test_call(monkeypatch, {**_CK_ROW, "run_1stage": True})
    args, kwargs = _key(has_activation_scales=True)
    with captured_logs() as logs, hooks.set_sort_impl(_sort_not_reached):
        assert a8w8_pt.LOCAL.dispatch_record(args, kwargs) is None
        assert a8w8_pt.PATH.run(call) is paths.DECLINED
    assert logs == []


def test_a_call_whose_relookup_raises_is_declined(monkeypatch):
    from moe_dispatch.differential import captured_logs

    from aiter.moev2 import hooks, paths
    from aiter.moev2.migration import a8w8_pt, local

    def lookup(problem):
        if problem.shape.m == 4:
            raise RuntimeError("the second lookup raises")

    _patch_lookup(monkeypatch, lookup)
    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(local, "get_cu_num", lambda: 256)
    call = _per_tensor_op_call()
    call["hidden_states"] = torch.empty(3, 64, dtype=dtypes.bf16)
    with captured_logs() as logs, hooks.set_sort_impl(_sort_not_reached):
        assert a8w8_pt.PATH.run(call) is paths.DECLINED
    assert logs == []


@pytest.mark.parametrize(
    "shuffle",
    [{"is_shuffled": False}, {"is_shuffled": True, "opus_weights_shuffled": False}],
)
def test_unshuffled_fp8_on_gfx950_raises_like_legacy(shuffle):
    from moe_dispatch.differential import captured_logs

    from aiter.moev2.migration import a8w8_pt

    args, kwargs = _key(**shuffle)
    # Load both tables first so their load messages are not in the compared logs.
    with captured_logs():
        legacy.get_2stage_cfgs.__wrapped__(*_key()[0])
        tuned_table.digest()
    with captured_logs() as legacy_logs, pytest.raises(RuntimeError) as legacy_error:
        legacy.get_2stage_cfgs.__wrapped__(*args, **kwargs)
    with captured_logs() as v2_logs, pytest.raises(RuntimeError) as v2_error:
        a8w8_pt.LOCAL.dispatch_record(args, kwargs)
    assert "shuffle_weight() layout" in str(legacy_error.value)
    assert str(v2_error.value) == str(legacy_error.value)
    assert v2_logs == legacy_logs and len(v2_logs) == 2


def test_a_tuned_ck_row_on_unshuffled_gfx950_fp8_raises_before_logging(
    monkeypatch, caplog
):
    from aiter.moev2.migration import a8w8_pt

    row = {
        "kernelName1": "moe_ck2stages_gemm1_256x32x64x128_1x4_MulABScale_v1_Nswizzle0_Quant1_MulRoutedWeight1_silu_F8_F8_B16",
        "kernelName2": "moe_ck2stages_gemm2_256x32x64x128_1x4_MulABScaleExpertWeight_v1_Nswizzle0_Quant1_MulRoutedWeight0_F8_F8_B16",
        "block_m": 32,
        "ksplit": 0,
    }
    _patch_lookup(monkeypatch, lambda problem: row)
    # caplog listens on the root logger; aiter's logger does not propagate.
    monkeypatch.setattr(logging.getLogger("aiter"), "propagate", True)
    with (
        caplog.at_level(logging.INFO, logger="aiter"),
        pytest.raises(RuntimeError, match="shuffle_weight"),
    ):
        resolver.resolve(_problem(is_shuffled=False), a8w8_pt.SEGMENTS)
    assert caplog.text == ""
    assert resolver.resolve(_problem(), a8w8_pt.SEGMENTS).plan.source == "tuned"


def test_the_executor_walks_the_plan_and_frees_the_run_on_return(monkeypatch):
    import gc
    import weakref

    from aiter.moev2.dispatch.ops import Op
    from aiter.moev2.dispatch.plan import MoePlan, SegmentChoice
    from aiter.moev2.execute import executor
    from aiter.moev2.execute.metadata import MOEMetadata
    from aiter.ops.flydsl.moe_common import GateMode

    seen, sorted_refs = [], []

    class Own(Segment):
        def __init__(self, name, covers, run):
            self.name, self.covers, self._run = name, covers, run

        def execute(self, run, params):
            seen.append((self.name, params.get("block_m")))
            self._run(run)

    def sort(run):
        run.values["sorted"] = torch.arange(4)
        sorted_refs.append(weakref.ref(run.values["sorted"]))

    def reduce(run):
        run.values["out"] = run.values["sorted"].float().view(2, 2)

    c = executor.Call(
        {"hidden_states": torch.empty(2, 4, dtype=dtypes.bf16), "output": None},
        ActivationType.Silu,
        QuantType.No,
        GateMode.SEPARATED,
        None,
        2,
        1,
        1,
        4,
        4,
        False,
        1,
        dtypes.bf16,
    )
    metadata = MOEMetadata(None, None, 32, 0)

    def plan(*segments):
        return MoePlan(
            tuple(SegmentChoice(s, Params(block_m=32)) for s in segments), "default"
        )

    walk = plan(
        Own("own.sort", (Op.SORT, Op.SORT), sort),
        Own("own.rest", (Op.QUANT_A1, Op.REDUCE), reduce),
    )
    gc.disable()
    try:
        out = executor.run(c, metadata, walk, dtypes.bf16)
        # Freed by reference counting, as legacy's locals are on return: a cycle
        # would hand the next call other blocks than legacy's next call gets.
        assert sorted_refs[0]() is None
    finally:
        gc.enable()
    assert seen == [("own.sort", 32), ("own.rest", 32)]
    assert out.tolist() == [[0.0, 1.0], [2.0, 3.0]]
    lone = Segment()
    lone.name, lone.covers = "lone", (Op.ACT, Op.ACT)
    with pytest.raises(NotImplementedError, match="lone: no execute"):
        executor.run(c, metadata, plan(lone), dtypes.bf16)
    # In the call cache's check mode, a segment writes exactly the kinds the plan says
    # it hands on: its primary and side outputs (the last one, the output).
    monkeypatch.setenv("AITER_MOEV2_CALL_CACHE", "check")
    call_cache.clear()
    sorted_buf, tokens = buf.Buf("sorted", None), buf.Buf("tokens", None)
    declared = dataclasses.replace(walk, boundaries=(sorted_buf,))
    assert executor.run(c, metadata, declared, dtypes.bf16).tolist() == out.tolist()

    def sort_and_quant(run):
        sort(run)
        run.values["tokens"] = (None, None)

    leaky = dataclasses.replace(
        plan(
            Own("own.sort", (Op.SORT, Op.SORT), sort_and_quant),
            Own("own.rest", (Op.QUANT_A1, Op.REDUCE), reduce),
        ),
        boundaries=(sorted_buf,),
    )
    with pytest.raises(
        AssertionError,
        match=r"own.sort wrote \['sorted', 'tokens'\]; its plan hands on \['sorted'\]",
    ):
        executor.run(c, metadata, leaky, dtypes.bf16)
    sided = dataclasses.replace(leaky, side_outputs=((tokens,),))
    assert executor.run(c, metadata, sided, dtypes.bf16).tolist() == out.tolist()


def test_the_fhmoe_stages_take_no_flydsl_call_arguments():
    """Stage 2 takes only the plan's settings (they decided whether the sort zeroed
    the output), none of the plain FlyDSL stage 2's call arguments."""
    from aiter.moev2.segments import flydsl_fhmoe

    run = types.SimpleNamespace(
        stage1_func=flydsl_fhmoe._flydsl_fhmoe_stage1_wrapper,
        stage2_func=flydsl_fhmoe._flydsl_fhmoe_stage2_wrapper,
        facts=CallFacts(force_reduce=True, out_over_4gib=True),
    )
    for gemm1 in (
        flydsl_fhmoe.FlydslFhmoeGemm1(),
        flydsl_fhmoe.FlydslFhmoeGemm1Quant(),
    ):
        assert gemm1.stage1_args(run, None) == {}
    assert flydsl_fhmoe.FlydslFhmoeGemm2().stage2_args(run, Params()) == {
        "force_reduce": True,
        "stage2_fp8": False,
        "requires_reduce": True,
    }


def test_the_flydsl_stage2_arguments_keep_legacys_order():
    from aiter.moev2.segments.flydsl import _flydsl_stage2_wrapper
    from aiter.moev2.segments.mxfp4 import _flydsl_stage2_args

    topk_ids = object()
    stage2 = functools.partial(_flydsl_stage2_wrapper, skip_dropped_routes=True)
    run = types.SimpleNamespace(
        stage2_func=_flydsl_stage2_wrapper,
        c={"expert_mask": None, "num_local_tokens": None, "doweight_stage1": False},
        metadata=types.SimpleNamespace(stage2=stage2),
        values={"sorted": types.SimpleNamespace(topk_ids=topk_ids)},
        facts=CallFacts(),
    )
    args = _flydsl_stage2_args(run)
    # The plan's stage 2 settings, then legacy's arguments in legacy's order.
    assert list(args) == [
        "force_reduce",
        "stage2_fp8",
        "requires_reduce",
        "topk_ids",
        "use_valid_token_count",
    ]
    assert not (args["force_reduce"] or args["stage2_fp8"] or args["requires_reduce"])
    assert args["topk_ids"] is topk_ids


@pytest.mark.parametrize(
    "a2_scale,zeroed", [(None, True), (torch.ones(1, dtype=torch.float32), False)]
)
@pytest.mark.parametrize("row_major", [True, False])
def test_two_stage_inputs_contiguous_and_a2_zeroed_like_legacy(
    monkeypatch, a2_scale, zeroed, row_major
):
    from aiter.moev2 import hooks
    from aiter.moev2.migration import a8w8_pt, local
    from aiter.moev2.segments.quant import QuantA1

    class Stop(Exception):
        pass

    def sort(topk_ids, topk_weights, num_experts, model_dim, moebuf_dtype, *args, **kw):
        empty = torch.empty(0, dtype=torch.int32)
        out = torch.empty(topk_ids.shape[0], model_dim, dtype=moebuf_dtype)
        return empty, empty, empty, empty, out

    def quant_a1(self, quant_type, hidden_states, *args, **kwargs):
        seen.append(hidden_states.is_contiguous())
        return hidden_states, None

    def record_kernel(stage, call):
        raise Stop

    zeros = torch.zeros
    zeroed_shapes = []

    def spy_zeros(*shape, **kwargs):
        zeroed_shapes.append(tuple(shape[0] if len(shape) == 1 else shape))
        return zeros(*shape, **kwargs)

    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(local, "get_cu_num", lambda: 256)
    _patch_lookup(monkeypatch, lambda problem: None)
    monkeypatch.setattr(QuantA1, "run", quant_a1)
    monkeypatch.setattr(hooks, "record_kernel", record_kernel)
    monkeypatch.setattr(torch, "zeros", spy_zeros)
    seen = []
    call = _per_tensor_op_call()
    wide = torch.empty(2, 128, dtype=dtypes.bf16)
    # [:, :64] keeps unit column stride (legacy copies it late); [:, ::2] does not.
    call["hidden_states"] = wide[:, :64] if row_major else wide[:, ::2]
    call["a2_scale"] = a2_scale
    with hooks.set_sort_impl(sort), pytest.raises(Stop):
        a8w8_pt.PATH.run(call)
    assert seen == [True]
    assert ((2, 2, 16) in zeroed_shapes) == zeroed


def test_stage_one_output_lives_until_the_run_returns(monkeypatch):
    import gc
    import weakref
    from dataclasses import replace

    from aiter.moev2 import hooks
    from aiter.moev2.execute import executor
    from aiter.moev2.migration import a8w8_pt, local
    from aiter.moev2.segments.quant import QuantA1, QuantInter

    def sort(topk_ids, topk_weights, num_experts, model_dim, moebuf_dtype, *args, **kw):
        empty = torch.empty(0, dtype=torch.int32)
        out = torch.empty(topk_ids.shape[0], model_dim, dtype=moebuf_dtype)
        return empty, empty, empty, empty, out

    a2_refs, alive_in_stage2 = [], []

    def stage1(a1, w1, w2, ids, expert_ids, num_valid, a2, topk, **kwargs):
        a2_refs.append(weakref.ref(a2))
        return a2

    def stage2(a2, w1, w2, ids, expert_ids, num_valid, out, topk, **kwargs):
        alive_in_stage2.append(a2_refs[0]() is not None)

    real_run = executor.run

    def run(c, metadata, plan, q_dtype_a, **kwargs):
        metadata = replace(metadata, stage1=stage1, stage2=stage2)
        return real_run(c, metadata, plan, q_dtype_a, **kwargs)

    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(local, "get_cu_num", lambda: 256)
    _patch_lookup(monkeypatch, lambda problem: None)
    monkeypatch.setattr(local.executor, "run", run)
    monkeypatch.setattr(QuantA1, "run", lambda self, qt, x, *a, **k: (x, None))
    monkeypatch.setattr(
        QuantInter, "run", lambda self, qt, a2, *a, **k: (torch.empty_like(a2), None)
    )
    gc.disable()
    try:
        with hooks.set_sort_impl(sort):
            a8w8_pt.PATH.run(_per_tensor_op_call())
        # Legacy frees it when `fused_moe_2stages` returns, not when the intermediate
        # quantization replaces it: stage 2's allocations must not reuse its block.
        assert alive_in_stage2 == [True]
        assert a2_refs[0]() is None
    finally:
        gc.enable()


def test_a_strided_input_is_copied_before_the_output_overlap_check(monkeypatch):
    from aiter.moev2 import hooks
    from aiter.moev2.migration import a8w8_pt, local
    from aiter.moev2.segments.quant import QuantA1

    class Stop(Exception):
        pass

    def sort(topk_ids, topk_weights, num_experts, model_dim, moebuf_dtype, *args, **kw):
        empty = torch.empty(0, dtype=torch.int32)
        return empty, empty, empty, empty, kw["output"]

    def stop(*args, **kwargs):
        raise Stop

    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(local, "get_cu_num", lambda: 256)
    _patch_lookup(monkeypatch, lambda problem: None)
    monkeypatch.setattr(QuantA1, "run", stop)
    call = _per_tensor_op_call()
    buf = torch.empty(256, dtype=dtypes.bf16)
    # Legacy copies a non-row-major input first, so the output may share its storage.
    call["hidden_states"] = buf.view(2, 128)[:, ::2]
    call["output"] = buf[:128].view(2, 64)
    with hooks.set_sort_impl(sort), pytest.raises(Stop):
        a8w8_pt.PATH.run(call)


def _a4w4_problem(
    token=64,
    shape=(7168, 256, 256, 8),
    doweight=False,
    activation=ActivationType.Silu,
    **kwargs,
):
    args = (token, *shape, dtypes.bf16, dtypes.fp4x2, dtypes.fp4x2)
    args += (QuantType.per_1x32, True, activation, doweight, 0, 0)
    return MoeProblem.from_legacy_key(*args, **kwargs, arch="gfx950", cu_num=256)


def _a4w4_resolve(monkeypatch, problem, row=None):
    from aiter.moev2.migration import a4w4

    _patch_lookup(monkeypatch, lambda p: row)
    return resolver.resolve(problem, a4w4.SEGMENTS)


_MXMOE_ROW = {
    "block_m": 16,
    "ksplit": 0,
    "run_1stage": 0,
    "kernelName1": "flydsl_mxmoe_g1_a4w4_16x128x256_f16in_hpf_nt_xcd4",
    "kernelName2": "flydsl_moe2_layout_afp4_wfp4_bf16_t16x128x128_atomic_nt_sbm16",
}
_MXMOE_SHAPE = (5120, 640, 128, 3)


def test_untuned_fallbacks_are_reported_once_per_shape_as_legacy(monkeypatch):
    from moe_dispatch.differential import captured_logs

    import aiter.fused_moe as fm
    from aiter import logger
    from aiter.moev2.segments import base

    monkeypatch.setattr(fm, "_untuned_flydsl_reported", set())
    monkeypatch.setattr(base, "_untuned_reported", set())
    keys = _a4w4_problem(is_shuffled=True).log_keys()
    same_shape = (*keys[:2], 2 * keys[2], *keys[3:])
    other_shape = (*keys[:3], 2 * keys[3], *keys[4:])
    with captured_logs() as legacy:
        for k in (keys, same_shape, other_shape):
            fm._warn_untuned_flydsl(k, "heuristic FlyDSL fallback")
    with captured_logs() as v2:
        for k in (keys, same_shape, other_shape):
            UntunedFallback(k, "heuristic FlyDSL fallback").emit(logger)
    assert v2 == legacy
    assert [level for level, _ in v2] == [logging.WARNING, logging.WARNING]


def test_a4w4_defaults_follow_the_legacy_branches(monkeypatch):
    res = _a4w4_resolve(monkeypatch, _a4w4_problem(is_shuffled=True))
    assert res.plan.structure()[0] == (
        "sort", "quant.a1", "flydsl.gemm1", "quant.inter", "flydsl.gemm2"
    )  # fmt: skip
    assert (res.metadata.block_m, res.metadata.ksplit) == (32, -1)
    kn1 = res.metadata.stage1.keywords["kernelName"]
    assert kn1 == "flydsl_moe1_afp4_wfp4_bf16_t32x128x256_w2"
    assert "using heuristic FlyDSL fallback" in res.logs[-1][1]
    assert isinstance(res.logs[-1][1], UntunedFallback)
    # doweight_stage1 rules FlyDSL out: CK-Tile split-K at decode sizes, else CK.
    dw = _a4w4_problem(token=1, doweight=True, is_shuffled=True)
    res = _a4w4_resolve(monkeypatch, dw)
    assert res.plan.structure()[0] == (
        "sort", "quant.a1", "cktile.gemm1", "quant.inter", "cktile.gemm2"
    )  # fmt: skip
    stage1 = res.metadata.stage1
    assert stage1.func.__name__ == "cktile_moe_stage1"
    assert stage1.keywords["post_activation_layout"] == "auto"
    assert res.metadata.block_m == 16
    assert stage1.keywords["split_k"] == res.metadata.ksplit > 1
    assert res.metadata.stage2.func.__name__ == "cktile_moe_stage2"
    assert not res.logs or "CK-Tile" not in res.logs[-1][1]
    dw = _a4w4_problem(token=4096, doweight=True, is_shuffled=True)
    res = _a4w4_resolve(monkeypatch, dw)
    assert res.plan.structure()[0][2] == "ck.gemm1"
    assert res.metadata.stage1.func.__name__ == "ck_moe_stage1"


def test_a4w4_situv2_and_swiglu_defaults_follow_the_legacy_branches(monkeypatch):
    situv2 = functools.partial(_a4w4_problem, activation=ActivationType.Situv2)
    res = _a4w4_resolve(monkeypatch, situv2(is_shuffled=True))
    assert res.plan.structure()[0] == (
        "sort.aux", "quant.a1", "mxmoe.gemm1", "mxmoe.gemm2"
    )  # fmt: skip
    assert (res.metadata.block_m, res.metadata.ksplit) == (64, 0)
    assert res.metadata.stage1.keywords["kernelName1"] == (
        "flydsl_mxmoe_g1_a4w4_64x256x256_situv2"
    )
    assert "using heuristic MXMOE fallback" in res.logs[-1][1]
    # Bias rules the MXMOE fallback out: the FlyDSL heuristic, which ignores it.
    res = _a4w4_resolve(monkeypatch, situv2(is_shuffled=True, has_stage1_bias=True))
    assert res.plan.structure()[0][2] == "flydsl.gemm1"
    assert not (res.metadata.has_bias or res.metadata.stage2_has_bias)
    res = _a4w4_resolve(monkeypatch, situv2(is_shuffled=False))
    assert "CK-Tile split-K MXFP4 or CK 2-stage SiTUv2 is not ported" in res.declined

    swiglu = functools.partial(_a4w4_problem, activation=ActivationType.Swiglu)
    res = _a4w4_resolve(monkeypatch, swiglu(is_shuffled=True))
    assert res.plan.structure()[0][2] == "flydsl.gemm1"
    # The legacy `enable_bias`: on for Swiglu with a 16-bit output, bias or not.
    assert res.metadata.has_bias and res.metadata.stage2_has_bias
    # Unshuffled: CK-Tile with a split-K of 2 or more, the key's bias, no layout option.
    res = _a4w4_resolve(
        monkeypatch,
        swiglu(is_shuffled=False, has_stage1_bias=True, has_stage2_bias=True),
    )
    assert res.plan.structure()[0][2] == "cktile.gemm1"
    stage1 = res.metadata.stage1
    assert stage1.keywords["split_k"] == res.metadata.ksplit >= 2
    assert "post_activation_layout" not in stage1.keywords
    assert res.metadata.has_bias and res.metadata.stage2_has_bias
    assert "routing to CK-Tile (ROCM-25478)" in res.logs[-1][1]


def test_a_bypassed_situv2_row_skips_the_mxmoe_fallback_as_legacy(monkeypatch):
    from aiter.moev2.dispatch import ranking
    from aiter.moev2.migration import a4w4
    from aiter.moev2.segments import base

    # The legacy MXMOE fallback needs `cfg is None`: under AITER_BYPASS_TUNE_CONFIG a
    # kept row sends the call to the next branch.
    monkeypatch.setenv("AITER_BYPASS_TUNE_CONFIG", "1")
    row = {"block_m": 32, "ksplit": 0, "run_1stage": 0}
    row.update(
        kernelName1="flydsl_moe1_afp4_wfp4_bf16_t32x128x256_w2",
        kernelName2="flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic_bnt2",
    )
    args = (64, 7168, 256, 256, 8, dtypes.bf16, dtypes.fp4x2, dtypes.fp4x2)
    args += (QuantType.per_1x32, True, ActivationType.Situv2, False, 0, 0)
    situv2 = {
        "situ_beta": DEFAULT_SITUV2_BETA,
        "situ_linear_beta": DEFAULT_SITUV2_LINEAR_BETA,
    }
    kwargs = {"is_shuffled": True, **situv2}
    p = MoeProblem.from_legacy_key(*args, **kwargs, arch="gfx950", cu_num=256)
    assert ranking.PREDICATES["mxmoe_fallback"](p)
    _both_read(monkeypatch, ({tuned.exact_key(p): row}, {}))
    _legacy_and_v2(a4w4, args, kwargs)  # legacy loads its tables
    monkeypatch.setattr(legacy, "_untuned_flydsl_reported", set())
    monkeypatch.setattr(base, "_untuned_reported", set())
    (ref, ref_logs), (v2, v2_logs) = _legacy_and_v2(a4w4, args, kwargs)
    assert v2 == ref and v2_logs == ref_logs
    assert v2["stage1"]["fn"] == "fused_moe._flydsl_stage1_wrapper"
    res = _a4w4_resolve(monkeypatch, p, row)
    assert res.plan.source == "override"
    # Without the FlyDSL heuristic (gate/up interleaved on separated weights) the next
    # branch is CK-Tile split-K or CK.
    p = _a4w4_problem(
        activation=ActivationType.Situv2,
        is_shuffled=True,
        gate_up_interleave=True,
        **situv2,
    )
    assert ranking.PREDICATES["mxmoe_fallback"](p)
    res = _a4w4_resolve(monkeypatch, p, row)
    assert "CK-Tile split-K MXFP4 or CK 2-stage SiTUv2 is not ported" in res.declined


def test_a4w4_tuned_cktile_stage2_rows(monkeypatch):
    swiglu = functools.partial(
        _a4w4_problem, activation=ActivationType.Swiglu, is_shuffled=True
    )
    row = {"block_m": 32, "ksplit": 0, "run_1stage": 0}
    row.update(
        kernelName1="flydsl_moe1_afp4_wfp4_bf16_t32x128x256_w2",
        kernelName2="cktile_moe2_bm32",
    )
    res = _a4w4_resolve(monkeypatch, swiglu(), row)
    assert res.plan.structure()[0][-1] == "cktile.gemm2"
    assert res.metadata.stage2.func.__name__ == "cktile_moe_stage2"
    # The legacy tuned FlyDSL branch: `enable_bias` on both stages.
    assert res.metadata.has_bias and res.metadata.stage2_has_bias
    # CK-Tile's MXFP4 stage 2 is unsafe when inter_dim % 256: the row is discarded.
    res = _a4w4_resolve(monkeypatch, swiglu(shape=(7168, 384, 256, 8)), row)
    assert any(
        "discarding unsafe CK-Tile MXFP4 stage2 config for inter_dim=384" in m
        for _, m in res.logs
    )
    assert res.plan.structure()[0][-1] == "flydsl.gemm2"
    # Legacy builds the alias as a CK stage 2 name in its tuned branches.
    row["kernelName2"] = "swiglu_mxfp4_bf16_cktile"
    assert _a4w4_resolve(monkeypatch, swiglu(), row).plan is None


_ALIAS = "swiglu_mxfp4_bf16_cktile"


def test_a16w4_cktile_alias_rows(monkeypatch):
    swiglu = functools.partial(
        _a16w4_problem,
        activation=ActivationType.Swiglu,
        token=1,
        shape=(3072, 512, 128, 4),
    )
    row = {"block_m": 64, "ksplit": 4, "run_1stage": 0}
    row.update(kernelName1=_ALIAS, kernelName2=_ALIAS)
    # Legacy reads the alias as "a tuned row exists" and runs its CK-Tile branches with
    # the row's ksplit.
    res = _a16w4_resolve(monkeypatch, swiglu(), row)
    assert " | ".join(res.plan.structure()[0]) == (
        "sort | quant.a1 | cktile.gemm1 | quant.inter | cktile.gemm2"
    )
    stage1 = res.metadata.stage1
    assert stage1.func.__name__ == "cktile_moe_stage1"
    assert stage1.keywords["split_k"] == res.metadata.ksplit == 4
    assert stage1.keywords["post_activation_layout"] == "standard"
    # Not preshuffled, legacy builds ASM stage 1 with a CK stage 2 named after the alias.
    res = _a16w4_resolve(monkeypatch, swiglu(is_shuffled=False), row)
    assert "alias tuned row outside the CK-Tile branches" in res.declined
    row["kernelName1"] = "flydsl_moe1_abf16_wfp4_bf16_t16x128x256_w2"
    res = _a16w4_resolve(monkeypatch, swiglu(), row)
    assert res.plan is None


def test_a16w4_flydsl_rows_discarded_as_legacy(monkeypatch):
    row = {
        "block_m": 16,
        "ksplit": 0,
        "run_1stage": 0,
        "kernelName1": "flydsl_moe1_abf16_wfp4_bf16_t16x64x256_w3_xcd1_kw2",
        "kernelName2": "flydsl_moe2_abf16_wfp4_bf16_t16x128x256_atomic_bnt2",
    }
    swiglu = functools.partial(
        _a16w4_problem,
        activation=ActivationType.Swiglu,
        token=8,
        shape=(6144, 768, 129, 5),
    )

    def resolve(problem):
        res = _a16w4_resolve(monkeypatch, problem, row)
        warnings = [text for level, text in res.logs if level == logging.WARNING]
        return res.metadata.stage1.keywords.get("kernelName"), warnings

    for kwargs in ({}, {"block_size_M": 16}, {"has_stage1_bias": True}):
        assert resolve(swiglu(**kwargs)) == (row["kernelName1"], []), kwargs
    discards = (
        ({"gate_up_interleave": True}, "per-expert bias or interleaved gate/up"),
        ({"block_size_M": 32}, "block_size_M=32 differs from the row's block_m=16"),
    )
    for kwargs, warning in discards:
        kernel1, warnings = resolve(swiglu(**kwargs))
        assert kernel1 != row["kernelName1"], kwargs
        assert warning in warnings[0], (kwargs, warnings)


def _sort_bound_row(block_m, kernel1, kernel2):
    return {
        "block_m": block_m,
        "ksplit": 0,
        "run_1stage": 0,
        "kernelName1": kernel1,
        "kernelName2": kernel2,
    }


def _sort_bound_discard(family, block_size_M, block_m):
    return (
        f"[fused_moe] discarding {family} FlyDSL tuned config: block_size_M="
        f"{block_size_M} differs from the row's block_m={block_m}; using default "
        "heuristics"
    )


@pytest.mark.parametrize("name", ["a4w4", "a8w4", "a8w4-opus", "a16wi4", "mxfp8"])
def test_flydsl_sort_bound_rows_discarded_as_legacy(monkeypatch, name):
    from moe_dispatch import arch_sim

    from aiter.moev2.migration import a4w4, a8w4, a16wi4, mxfp8
    from aiter.moev2.segments import base
    from aiter.ops.flydsl.moe_common import GateMode

    # Shipped rows whose kernels take their tile from the name, the path and problem of
    # the call that reads them, and the untuned tile an M=8192 call sorts with without
    # the row: an override equal to it runs as it did before the row. The mxfp8 row
    # spells its fp8 output in the stage-1 name, as v2's table does.
    interleaved = {"gate_mode": GateMode.INTERLEAVE, "gate_up_interleave": True}
    path, problem, row, tile = {
        "a4w4": (
            a4w4,
            functools.partial(
                _a4w4_problem, shape=(2048, 512, 256, 8), is_shuffled=True
            ),
            _sort_bound_row(
                64,
                "flydsl_moe1_afp4_wfp4_bf16_t64x128x256_w4_bnt0_fp4",
                "flydsl_moe2_layout_afp4_wfp4_bf16_t64x256x256_reduce_sbm64",
            ),
            128,
        ),
        "a8w4": (
            a8w4,
            functools.partial(_a8w4_problem, **interleaved),
            _sort_bound_row(
                64,
                "flydsl_moe1_afp8_wfp4_bf16_t64x256x256_w3_gui_fp8",
                "flydsl_moe2_afp8_wfp4_bf16_t64x256x256_atomic_bnt2_persist",
            ),
            128,
        ),
        "a8w4-opus": (
            a8w4,
            functools.partial(_a8w4_problem, **interleaved),
            _sort_bound_row(
                32,
                "flydsl_moe1_afp8_wfp4_bf16_t32x128x256_w3_gui_fp8",
                "opus_moe2_afp8_wfp4_atomic_t32x128x256_sbm32_occ1_cache_b3_ws2",
            ),
            128,
        ),
        "a16wi4": (
            a16wi4,
            _a16wi4_problem,
            _sort_bound_row(
                64,
                "flydsl_moe1_abf16_wint4_bf16_t64x128x128_bnt0",
                "flydsl_moe2_abf16_wint4_bf16_t64x128x128_atomic",
            ),
            32,
        ),
        "mxfp8": (
            mxfp8,
            functools.partial(_mxfp8_problem, **interleaved),
            _sort_bound_row(
                64,
                "flydsl_moe1_afp8_wfp8_bf16_t64x128x256_w4_gui_fp8",
                "flydsl_moe2_layout_afp8_wfp8_bf16_t64x128x128_atomic_nt_sbm64",
            ),
            128,
        ),
    }[name]
    family = name.split("-")[0]
    other = next(b for b in (32, 64, 128) if b not in (row["block_m"], tile))
    monkeypatch.setattr(legacy, "_untuned_flydsl_reported", set())
    monkeypatch.setattr(base, "_untuned_reported", set())
    with arch_sim.simulated_arch("gfx950") as (gfx, cu_num):

        def resolve(block_size_M, with_row=True):
            args, kwargs = problem(token=8192, block_size_M=block_size_M).legacy_key()
            p = MoeProblem.from_legacy_key(*args, **kwargs, arch=gfx, cu_num=cu_num)
            _both_read(monkeypatch, ({tuned.exact_key(p): row} if with_row else {}, {}))
            return _legacy_and_v2(path, args, kwargs)

        for block_size_M in (None, row["block_m"], tile, other):
            (ref, logs), (v2, v2_logs) = resolve(block_size_M)
            assert (v2, v2_logs) == (ref, logs), block_size_M
            discard = _sort_bound_discard(family, block_size_M, row["block_m"])
            discarded = [m for _, m in logs if "block_size_M=" in m]
            if block_size_M in (None, row["block_m"]):
                assert not discarded, block_size_M
                stage1 = ref["stage1"]["kw"]["kernelName"]
                assert (stage1, ref["block_m"]) == (row["kernelName1"], row["block_m"])
            else:
                assert discarded == [discard], block_size_M
                (no_row, _), _ = resolve(block_size_M, with_row=False)
                assert ref == no_row, block_size_M
                assert ref["block_m"] == tile, block_size_M


def test_flydsl_sort_bound_discard_leaves_other_rows_as_legacy(monkeypatch):
    """The dedicated FHMoE table keeps its exact-row check (FHMoE raises at the call),
    a main-table FHMoE call discards as a `fused_moe` call does (path fhmoe too, also
    for rows of a stage 2 it has no segment for), the gfx942 a8w4 ("_g942") rows keep
    their stage-2 error, and a call with the other gate/up layout logs the layout
    discard alone."""
    from moe_dispatch import arch_sim, keys
    from moe_dispatch.differential import compare_fhmoe, legacy_fhmoe

    from aiter.moev2 import paths
    from aiter.moev2.segments.flydsl import _flydsl_sort_bound_family
    from aiter.moev2.segments.mxfp4 import mxfp4_row_rejection
    from aiter.ops.flydsl.moe_common import GateMode

    (fhmoe,) = [p for p in paths.registered().values() if p.entry == "fhmoe"]
    interleaved = {"gate_mode": GateMode.INTERLEAVE, "gate_up_interleave": True}
    with arch_sim.simulated_arch("gfx950") as (gfx, cu_num):
        # The dedicated table's a8w4 row at M=1 (block_m 32) under block_size_M=64.
        key = next(
            k
            for k in keys.fhmoe_keys(gfx, cu_num, dtypes.fp8)
            if k.args[:2] == (1, 7168)
        )
        key = dataclasses.replace(
            key, kwargs=tuple(sorted({**key.call_kwargs(), "block_size_M": 64}.items()))
        )
        assert compare_fhmoe(fhmoe, key) == ("claimed", None)
        ref, logs = legacy_fhmoe(key)
        assert ref["block_m"] == 32 and not [m for _, m in logs if "block_size_M=" in m]
        # A main-table FHMoE call: the row of a plain FlyDSL stage 2 is discarded.
        row = _sort_bound_row(
            32,
            "flydsl_moe1_afp8_wfp4_bf16_t32x64x256_w4_gui_kw4_fp8",
            "flydsl_moe2_afp8_wfp4_bf16_t32x256x128_atomic",
        )
        for block_size_M in (32, 128):
            p = _a8w4_problem(token=8192, block_size_M=block_size_M, **interleaved)
            args, kwargs = p.legacy_key()
            _both_read(monkeypatch, ({tuned.exact_key(p): row}, {}))
            key = keys.Key("fhmoe", "base", args, tuple(sorted(kwargs.items())))
            assert compare_fhmoe(fhmoe, key) == ("claimed", None), block_size_M
            ref, logs = legacy_fhmoe(key)
            discarded = [m for _, m in logs if "block_size_M=" in m]
            assert discarded == (
                [_sort_bound_discard("a8w4", 128, 32)] if block_size_M == 128 else []
            )
            assert ref["block_m"] == block_size_M
        # Rows with a stage 2 no fhmoe segment takes (layout, Opus, CK-Tile): legacy
        # discards and runs the FlyDSL heuristic, and path fhmoe, which runs legacy's
        # checks of such a row, does the same (the plan and the log lines).
        for problem, kernel1, kernel2 in (
            (
                _a8w4_problem,
                "flydsl_moe1_afp8_wfp4_bf16_t32x64x256_w3_gui_kw2_fp8",
                "flydsl_moe2_layout_afp8_wfp4_bf16_t32x256x256_atomic_nt_sbm32",
            ),
            (
                _a8w4_problem,
                "flydsl_moe1_afp8_wfp4_bf16_t32x128x256_w3_gui_fp8",
                "opus_moe2_afp8_wfp4_atomic_t32x128x256_sbm32_occ1_cache_b3_ws2",
            ),
            (
                _a8w4_problem,
                "flydsl_moe1_afp8_wfp4_bf16_t32x128x256_w4_gui_fp8",
                "cktile_a8w4_bm32",
            ),
            (
                _mxfp8_problem,
                "flydsl_moe1_afp8_wfp8_bf16_t32x64x256_gui_xcd4_kw2_fp8",
                "flydsl_moe2_layout_afp8_wfp8_bf16_t32x128x256_reduce_sbm32",
            ),
        ):
            p = problem(token=8192, block_size_M=128, **interleaved)
            args, kwargs = p.legacy_key()
            other_row = _sort_bound_row(32, kernel1, kernel2)
            _both_read(monkeypatch, ({tuned.exact_key(p): other_row}, {}))
            key = keys.Key("fhmoe", "base", args, tuple(sorted(kwargs.items())))
            assert compare_fhmoe(fhmoe, key) == ("claimed", None), kernel2
            ref, logs = legacy_fhmoe(key)
            family = _flydsl_sort_bound_family(kernel1)
            assert [m for _, m in logs if "block_size_M=" in m] == [
                _sort_bound_discard(family, 128, 32)
            ], kernel2
            assert ref["block_m"] == 128, kernel2
        # Gate and up separated: the layout discard comes first, alone (legacy then
        # raises, having no kernel for these weights).
        p = _a8w4_problem(token=8192, block_size_M=128)
        args, kwargs = p.legacy_key()
        _both_read(monkeypatch, ({tuned.exact_key(p): row}, {}))
        legacy.get_2stage_cfgs.cache_clear()
        ref, logs = _outcome(legacy.get_2stage_cfgs.__wrapped__, *args, **kwargs)
        discards = [m for _, m in logs if "discarding" in m]
        assert len(discards) == 1 and "gate/up weights" in discards[0], discards
        assert "error" in ref
        assert "gate/up weights" in mxfp4_row_rejection(p, row).warning
    g942 = _sort_bound_row(
        16,
        "flydsl_moe1_afp8_wfp4_bf16_t16x32x256_g942_kw2_qi",
        "flydsl_moe2_abf16_wfp4_bf16_t16x256x128_atomic_bnt2_persist",
    )
    assert _flydsl_sort_bound_family(g942["kernelName1"]) is None
    assert _flydsl_sort_bound_family(row["kernelName1"]) == "a8w4"
    with arch_sim.simulated_arch("gfx942") as (gfx, cu_num):
        p = _a8w4_problem(ActivationType.Situv2, arch=gfx, block_size_M=32, token=1)
        assert mxfp4_row_rejection(p, g942) is None
        args, kwargs = p.legacy_key()
        p = MoeProblem.from_legacy_key(*args, **kwargs, arch=gfx, cu_num=cu_num)
        _both_read(monkeypatch, ({tuned.exact_key(p): g942}, {}))
        legacy.get_2stage_cfgs.cache_clear()
        ref, logs = _outcome(legacy.get_2stage_cfgs.__wrapped__, *args, **kwargs)
        assert not [m for _, m in logs if "discarding" in m], logs
        assert ref["stage1"]["kw"]["kernelName"] == g942["kernelName1"], ref


def test_a4w4_cktile_alias_rows_follow_the_legacy_branch_order(monkeypatch):
    silu = functools.partial(_a4w4_problem, shape=(7168, 512, 256, 8), is_shuffled=True)
    row = {"block_m": 16, "ksplit": 2, "run_1stage": 0}
    row.update(kernelName1=_ALIAS, kernelName2=_ALIAS)
    # The heuristic FlyDSL branch comes before CK-Tile split-K.
    res = _a4w4_resolve(monkeypatch, silu(), row)
    assert "the heuristic FlyDSL branch takes the alias tuned row" in res.declined
    monkeypatch.setenv("AITER_FLYDSL_FORCE", "0")
    res = _a4w4_resolve(monkeypatch, _a4w4_problem(
        shape=(4096, 512, 64, 4), activation=ActivationType.Gelu, is_shuffled=True
    ), row)  # fmt: skip
    assert res.metadata.stage1.keywords["split_k"] == res.metadata.ksplit == 2
    # AITER_KSPLIT=-1: the branches see ksplit 0 (no split-K branch, ASM stage 1).
    monkeypatch.setenv("AITER_KSPLIT", "-1")
    res = _a4w4_resolve(monkeypatch, _a4w4_problem(
        shape=(4096, 512, 64, 4), activation=ActivationType.Gelu, is_shuffled=True
    ), row)  # fmt: skip
    assert "alias tuned row outside the CK-Tile branches" in res.declined
    monkeypatch.delenv("AITER_KSPLIT")
    # Legacy's tuned FlyDSL branch runs CK stage 1 under the alias name; its CK-Tile
    # branches run CK-Tile stage 2 whatever the row names.
    ck2 = (
        "moe_ck2stages_gemm2_256x32x128x128_1x4_MulABScaleExpertWeightShuffled_v3_"
        "Nswizzle0_Quant3_MulRoutedWeight1_FP4X2_FP4X2_B16"
    )
    for kn2, reason in (
        ("flydsl_moe2_afp4_wfp4_bf16_t32x128x128_atomic", "with a FlyDSL stage 2"),
        (ck2, "that is not CK-Tile"),
    ):
        row["kernelName2"] = kn2
        assert reason in _a4w4_resolve(monkeypatch, silu(), row).declined


def test_cktile_alias_rows_keep_the_stage2_bias(monkeypatch):
    # Legacy's CK-Tile branches pass the key's stage 2 bias whatever the row's stage 2.
    problem = _a16w4_problem(
        activation=ActivationType.Swiglu,
        token=1,
        shape=(3072, 512, 128, 4),
        has_stage1_bias=True,
        has_stage2_bias=True,
    )
    for kn2 in (_ALIAS, "cktile_moe2_bm32"):
        row = {"block_m": 64, "ksplit": 4, "run_1stage": 0}
        row.update(kernelName1=_ALIAS, kernelName2=kn2)
        res = _a16w4_resolve(monkeypatch, problem, row)
        assert res.plan.structure()[0][-1] == "cktile.gemm2"
        assert res.metadata.stage2_has_bias, kn2


def test_a16w4_defaults(monkeypatch):
    # SiTUv2: the FlyDSL a16w4 heuristic.
    res = _a16w4_resolve(monkeypatch, _a16w4_problem())
    assert res.plan.structure()[0][2] == "flydsl.gemm1"
    assert "abf16_wfp4" in res.metadata.stage1.keywords["kernelName"]
    # Swiglu: CK-Tile, unless its stage 2 is unsafe (inter_dim % 256) and FlyDSL takes
    # the shape; gate and up interleaved, the CK-Tile gate-up kernel.
    swiglu = functools.partial(_a16w4_problem, activation=ActivationType.Swiglu)
    res = _a16w4_resolve(monkeypatch, swiglu())
    assert res.metadata.stage1.func.__name__ == "cktile_moe_stage1"
    assert res.metadata.stage1.keywords["split_k"] >= 2
    res = _a16w4_resolve(monkeypatch, swiglu(shape=(4096, 384, 128, 8)))
    assert res.plan.structure()[0][2] == "flydsl.gemm1"
    from aiter.ops.flydsl.moe_common import GateMode

    interleaved = swiglu(gate_mode=GateMode.INTERLEAVE, gate_up_interleave=True)
    res = _a16w4_resolve(monkeypatch, interleaved)
    assert res.metadata.stage1.func.__name__ == "cktile_moe_stage1"
    assert res.metadata.stage1.keywords["split_k"] == 1
    # Relu2 with a gate-only w1: CK-Tile on gfx950, legacy CK on gfx942.
    relu2 = functools.partial(
        _a16w4_problem, activation=ActivationType.Relu2, g1u1=False
    )
    res = _a16w4_resolve(monkeypatch, relu2())
    assert res.metadata.stage1.func.__name__ == "cktile_moe_stage1"
    assert res.metadata.stage1.keywords["split_k"] == 1
    res = _a16w4_resolve(monkeypatch, relu2(arch="gfx942"))
    assert "CK 2-stage a16w4 is not ported" in res.declined
    # Half-prepacked (opus_weights_shuffled=False): cktile_relu2 does not cover
    # this. Without `cktile_split_k`'s own Relu2 exclusion, a shape whose default
    # split-K is above 1 falls through to it regardless (it only excludes fp4x2
    # Swiglu), and gets handed a CK-Tile split-K plan that has no gate-only Relu2
    # instance. Legacy raises for this instead. Force the split-K above 1 so the
    # test does not depend on `default_ksplit`'s own heuristic picking one for
    # this shape.
    from aiter.moev2.segments import ck_tile as ck_tile_mod

    monkeypatch.setattr(ck_tile_mod, "default_ksplit", lambda *a, **k: 14)
    res = _a16w4_resolve(monkeypatch, relu2(opus_weights_shuffled=False))
    assert res.metadata is None
    assert res.declined is not None
    # fp16 output, fully preshuffled: cktile_relu2 does not cover this either (it
    # requires bf16 output), and reaches the same cktile_split_k gap by a
    # different route than the shuffle case above. A decode-sized call
    # (token=1, topk=8, E=128, I=768, H=2048) with a default split-K above 1.
    fp16_out = MoeProblem.from_legacy_key(
        1,
        2048,
        768,
        128,
        8,
        dtypes.fp16,
        dtypes.bf16,
        dtypes.fp4x2,
        QuantType.per_1x32,
        False,
        ActivationType.Relu2,
        False,
        0,
        0,
        is_shuffled=True,
        opus_weights_shuffled=True,
        arch="gfx950",
        cu_num=256,
    )
    res = _a16w4_resolve(monkeypatch, fp16_out)
    assert res.metadata is None
    assert res.declined is not None


def test_a16w4_gelu_runs_ck_on_mxfp4_activations(monkeypatch):
    """Legacy quantizes GELU's bf16 activations to MXFP4 and runs CK's fp4 x fp4
    instances; CK-Tile split-K, which has no instance for them, raises at launch:
    declined. Those CK instances have no gfx942 code: the path leaves gfx942 GELU to
    legacy. CK has no bf16 x fp4 instance for the activations that stay bf16."""
    from aiter.moev2.dispatch.ranking_table import CK_2STAGE
    from aiter.moev2.migration import a16w4, local

    gelu = functools.partial(_a16w4_problem, activation=ActivationType.Gelu, token=16)
    res = _a16w4_resolve(monkeypatch, gelu())
    assert " | ".join(res.plan.structure()[0]) == CK_2STAGE
    # The local-token count, which the sort and the MXFP4 quantization honor.
    res = _a16w4_resolve(monkeypatch, gelu(has_num_local_tokens=True))
    assert " | ".join(res.plan.structure()[0]) == CK_2STAGE
    res = _a16w4_resolve(monkeypatch, gelu())
    stage1 = res.metadata.stage1
    assert stage1.func.__name__ == "ck_moe_stage1"
    assert stage1.keywords["activation"] == ActivationType.Gelu
    assert stage1.keywords["kernelName"] == ""
    assert a16w4.takes(gelu()) and not a16w4.takes(gelu(arch="gfx942"))
    call = {**_a4w4_op_call(), "activation": ActivationType.Gelu.value}
    call["quant_dtype_a"] = dtypes.bf16
    assert a16w4.why_not(call) is None
    for module in (local, a16w4):
        monkeypatch.setattr(module, "get_gfx_runtime", lambda: "gfx942")
    assert (
        a16w4.why_not(call) == "GELU on gfx942, where CK's fp4 instances have no code"
    )
    res = _a16w4_resolve(monkeypatch, gelu(token=1))
    assert res.declined.endswith(": CK-Tile split-K GELU is not ported"), res.declined
    # A FlyDSL a16w4 row the activation-agnostic lookup finds: discarded, then CK.
    row = {
        "block_m": 16,
        "ksplit": 0,
        "run_1stage": 0,
        "kernelName1": "flydsl_moe1_abf16_wfp4_bf16_t16x64x256_kw2",
        "kernelName2": "flydsl_moe2_abf16_wfp4_bf16_t16x128x256_atomic_xcd4",
    }
    res = _a16w4_resolve(monkeypatch, gelu(), row)
    assert res.metadata.stage1.func.__name__ == "ck_moe_stage1"
    warnings = [text for level, text in res.logs if level == logging.WARNING]
    assert "discarding FlyDSL tuned config for unsupported activation" in warnings[0]
    # The Swiglu alias row, which legacy runs as ASM stage 1 (the wrong activation).
    row.update(kernelName1=_ALIAS, kernelName2=_ALIAS)
    res = _a16w4_resolve(monkeypatch, gelu(), row)
    assert res.declined.startswith(f"no segments run kernelName1={_ALIAS}, ")


def test_a8w4_defaults_and_tuned_rows(monkeypatch):
    from aiter.moev2.migration import a8w4
    from aiter.ops.flydsl.moe_common import GateMode

    def resolve(problem, row=None):
        _patch_lookup(monkeypatch, lambda p: row)
        return resolver.resolve(problem, a8w4.SEGMENTS)

    # Gate and up interleaved: the FlyDSL heuristic with fp8 names (Silu, SiTUv2) and
    # the CK-Tile gate-up kernel (Swiglu); separated, declined: legacy raises, CK having
    # no kernel for it.
    interleaved = {"gate_mode": GateMode.INTERLEAVE, "gate_up_interleave": True}
    for activation in (ActivationType.Silu, ActivationType.Situv2):
        res = resolve(_a8w4_problem(activation, **interleaved))
        assert res.plan.structure()[0][2] == "flydsl.gemm1"
        kn1 = res.metadata.stage1.keywords["kernelName"]
        assert kn1.startswith("flydsl_moe1_afp8_wfp4") and kn1.endswith("_gui")
    res = resolve(_a8w4_problem(ActivationType.Swiglu, **interleaved))
    assert res.metadata.stage1.func.__name__ == "cktile_moe_stage1"
    assert res.metadata.stage1.keywords["split_k"] == 1 and res.metadata.block_m == 32
    for activation in (ActivationType.Silu, ActivationType.Swiglu):
        res = resolve(_a8w4_problem(activation))
        assert res.plan is None, activation
        assert res.declined.endswith(f": {_FP8_SEPARATED} is not ported"), res.declined
    # Tuned FlyDSL rows: a stage 1 quantizing to fp8, a layout GEMM2. Their "_gui"
    # stage 1 reads interleaved gate/up only, so legacy discards them for separated
    # gate and up, tagged or not.
    row = {
        "kernelName1": "flydsl_moe1_afp8_wfp4_bf16_t32x128x256_w4_gui_fp8",
        "kernelName2": "flydsl_moe2_afp8_wfp4_bf16_t32x128x128_atomic_bnt2",
        "block_m": 32,
        "ksplit": 0,
    }
    res = resolve(_a8w4_problem(**interleaved), row)
    assert res.plan.structure()[0][2] == "flydsl.gemm1_q"
    assert res.metadata.fuse_quant == "fp8"
    layout = {
        **row,
        "kernelName2": "flydsl_moe2_layout_afp8_wfp4_bf16_t32x128x256_reduce_nt_sbm32",
    }
    res = resolve(_a8w4_problem(**interleaved), layout)
    assert res.plan.structure()[0][-1] == "flydsl_layout.gemm2"
    assert res.metadata.stage1.keywords["out_dtype"] == "fp8"
    for separated in ({}, {"gate_up_interleave": False}):
        res = resolve(_a8w4_problem(**separated), row)
        assert res.plan is None, separated
        assert res.declined.endswith(f": {_FP8_SEPARATED} is not ported"), res.declined
    # Opus rows: the stage 2 launch from the row's sort block_m; legacy discards them for
    # weights not both preshuffled or with expert_mask, and, as their stage 1 reads
    # interleaved gate/up only, for separated gate and up.
    opus = {
        "kernelName1": "opus_moe1_afp8_wfp4_bf16_t64x384_gs_qgb3_aff32_p2_fp8",
        "kernelName2": "opus_moe2_afp8_wfp4_fp8_t64x256x256_sbm64_rbn3584",
        "block_m": 64,
        "ksplit": 0,
    }
    for separated in ({}, {"gate_up_interleave": False}):
        res = resolve(_a8w4_problem(**separated), opus)
        assert res.plan is None, separated
        assert res.declined.endswith(f": {_FP8_SEPARATED} is not ported"), res.declined
    res = resolve(_a8w4_problem(**interleaved), opus)
    assert res.plan.structure()[0][2:] == ("opus.gemm1", "opus.gemm2")
    assert res.metadata.stage1.keywords["block_m"] == 64
    assert res.metadata.stage2.keywords["launch"].sort_block_m == 64
    assert res.metadata.fuse_quant == "fp8" and not res.metadata.skip_inter_quant
    for kwargs in ({"opus_weights_shuffled": False}, {"is_ep": True}):
        res = resolve(_a8w4_problem(**interleaved, **kwargs), opus)
        assert res.plan.source != "tuned"
        assert any("Opus" in m for _, m in res.logs), kwargs
    # A `cktile_*` kernelName1 (legacy: ASM stage 1 under that name, todo 5.17, or a
    # default MXFP4 branch): no segment runs it.
    asm = {**opus, "kernelName1": "cktile_a8w4_bm64"}
    for row in (asm, {**asm, "ksplit": 2}):
        assert resolve(_a8w4_problem(), row).declined.startswith("no segments run ")
    # MXMOE a8w4 rows: quantizing inline or reading prequantized fp8, into a layout
    # GEMM2. Under EP, the BM16 row is still unsupported.
    mxmoe = {
        "kernelName1": "flydsl_mxmoe_g1_a8w4_16x128x256_f16in_hpf_nt_fp8out",
        "kernelName2": "flydsl_moe2_layout_afp8_wfp4_bf16_t16x256x128_atomic_sbm16",
        "block_m": 16,
        "ksplit": 0,
    }
    prequant = {
        "kernelName1": "flydsl_mxmoe_g1_a8w4_64x256x256_fp8out_xcd2",
        "kernelName2": "flydsl_moe2_layout_afp8_wfp4_bf16_t64x128x128_atomic_sbm64",
        "block_m": 64,
        "ksplit": 0,
    }
    shape = (8, 4096, 256, 256, 6, dtypes.bf16, dtypes.fp8, dtypes.fp4x2)
    shape += (QuantType.per_1x32, True, ActivationType.Silu, False, 0, 0)
    # The inline-quant stage 1 quantizes the activations itself: no quant.a1 segment.
    for row, prequantized, structure in (
        (mxmoe, False, ("sort.aux", "mxmoe.gemm1_raw", "mxmoe.gemm2")),
        (prequant, True, ("sort.aux", "quant.a1", "mxmoe.gemm1", "mxmoe.gemm2")),
    ):
        p = MoeProblem.from_legacy_key(
            *shape, is_shuffled=True, arch="gfx950", cu_num=256
        )
        res = resolve(p, row)
        assert res.plan.structure()[0] == structure
        assert res.metadata.stage1.keywords["kernelName1"] == row["kernelName1"]
        assert res.metadata.prequant is prequantized
    p = MoeProblem.from_legacy_key(
        *shape, is_shuffled=True, is_ep=True, **interleaved, arch="gfx950", cu_num=256
    )
    assert resolve(p, mxmoe).plan.source != "tuned"
    assert resolve(p, prequant).plan.source == "tuned"


def test_flydsl_layout_check_leaves_gfx942_a8w4_stage1_to_its_input_check():
    from aiter.moev2.segments.flydsl import _flydsl_stage1_layout_mismatch
    from aiter.ops.flydsl.moe_common import GateMode

    layouts = list(itertools.product(GateMode, (None, False, True)))
    for gate_mode, gate_up_interleave in layouts:
        assert (
            _flydsl_stage1_layout_mismatch(
                "flydsl_moe1_afp8_wfp4_bf16_t16x128x128_g942_kw2",
                gate_mode,
                gate_up_interleave,
            )
            is None
        ), (gate_mode, gate_up_interleave)
    gui = "flydsl_moe1_afp8_wfp4_bf16_t32x128x256_w2_gui"
    assert _flydsl_stage1_layout_mismatch(gui, GateMode.INTERLEAVE, True) is None
    assert _flydsl_stage1_layout_mismatch(gui, GateMode.SEPARATED, None)


def test_consistency_flags_come_from_the_boundaries(monkeypatch):
    """`fuse_quant`, `skip_inter_quant` and `output_aux` are read off the plan's
    boundaries (`resolver.boundary_flags`): an Opus layout GEMM2 reads the v2 layout,
    which only a stage 1 quantizing the intermediate itself writes."""
    from aiter.moev2.migration import a8w4

    def resolve(problem, row):
        _patch_lookup(monkeypatch, lambda p: row)
        return resolver.resolve(problem, a8w4.SEGMENTS)

    opus = {
        "kernelName1": "opus_moe1_afp8_wfp4_bf16_t64x384_gs_qgb3_aff32_p2_fp8",
        "kernelName2": "opus_moe2_layout_afp8_wfp4_fp8_t64x256x256_sbm64_rbn3584",
        "block_m": 64,
        "ksplit": 0,
    }
    flydsl = {
        **opus,
        "kernelName1": "flydsl_moe1_afp8_wfp4_bf16_t64x128x256_w2_gui_fp8",
    }
    # FlyDSL's "_gui" and Opus's a8w4 stage 1 read interleaved gate/up only.
    interleaved = _a8w4_problem(**_interleaved())
    for row, gemm1 in ((opus, "opus.gemm1"), (flydsl, "flydsl.gemm1_q")):
        p = interleaved
        res = resolve(p, row)
        assert res.plan.structure()[0][2:] == (gemm1, "opus.gemm2")
        inter = res.plan.boundaries[2]
        assert (inter.rows, inter.scales) == ("expert_sorted", "v2")
        m = res.metadata
        assert m.skip_inter_quant and m.fuse_quant == "fp8" and m.output_aux is False
        not_layout = {**row, "kernelName2": opus["kernelName2"].replace("_layout", "")}
        m = resolve(p, not_layout).metadata
        assert not m.skip_inter_quant and m.fuse_quant == "fp8"
    plain = {**flydsl, "kernelName1": "flydsl_moe1_afp8_wfp4_bf16_t64x128x256_w2_gui"}
    assert "the chosen kernels disagree" in resolve(interleaved, plain).declined
    # The scatter epilog reads the auxiliary sort.
    scatter = {
        "kernelName1": "flydsl_moe1_afp8_wfp4_bf16_t128x256x256_bnt0_gui_fp8",
        "kernelName2": "flydsl_moe2_layout_afp8_wfp4_bf16_t128x256x256_scatter_sbm128",
        "block_m": 128,
        "ksplit": 0,
    }
    res = resolve(interleaved, scatter)
    assert res.plan.structure()[0][-1] == "flydsl_layout.gemm2_scatter"
    m = res.metadata
    assert m.output_aux == "opus" and m.skip_inter_quant and m.fuse_quant == "fp8"


def test_a8w4_mxmoe_opus_and_padded_opus_rows_run_as_legacy(monkeypatch):
    """An MXMOE a8w4 stage 1 with an Opus stage 2 (the dsv4 rows, 5.103) runs as
    legacy builds it: the auxiliary sort, MXMOE's sorted fp8 intermediate into Opus,
    which takes no padding; legacy raises before its row checks for a non-fp8
    `q_dtype_a2` or fp8 input without its scales, and discards the row for separated
    gate/up. An Opus row runs a padded call with the padding legacy hands both stages
    (1h.2)."""
    from moe_dispatch import arch_sim

    from aiter.jit.core import AITER_CONFIGS
    from aiter.moev2.migration import a8w4
    from aiter.ops.flydsl.moe_common import GateMode

    # Merged here, so legacy logs no merge while the comparison captures its lines.
    assert AITER_CONFIGS.AITER_CONFIG_FMOE_FILE
    mxmoe = {
        "kernelName1": "flydsl_mxmoe_g1_a8w4_32x256x256_nt_fp8out_xcd4",
        "kernelName2": "opus_moe2_afp8_wfp4_fp8_t64x256x256_sbm32_rbn3584",
        "block_m": 32,
        "ksplit": 0,
        "run_1stage": 0,
    }
    opus = {
        "kernelName1": "opus_moe1_afp8_wfp4_bf16_t128x256_gs_qgb2_fp8",
        "kernelName2": "opus_moe2_afp8_wfp4_fp8_t64x256x256_sbm128_rbn3072",
        "block_m": 128,
        "ksplit": 0,
        "run_1stage": 0,
    }
    fp8 = (dtypes.bf16, dtypes.fp8, dtypes.fp4x2, QuantType.per_1x32, True)
    interleaved = {"is_shuffled": True, "gate_mode": GateMode.INTERLEAVE}
    with arch_sim.simulated_arch("gfx950") as (gfx, cu_num):
        cases = (
            (mxmoe, (2048, 7168, 512, 384, 6, *fp8, ActivationType.Silu), (0, 0)),
            (opus, (4096, 3584, 512, 896, 16, *fp8, ActivationType.Situv2), (0, 0)),
            (opus, (4096, 3584, 512, 896, 16, *fp8, ActivationType.Situv2), (128, 128)),
        )
        for row, args, pads in cases:
            args = (*args, False, *pads)
            p = MoeProblem.from_legacy_key(
                *args, **interleaved, arch=gfx, cu_num=cu_num
            )
            _both_read(monkeypatch, ({tuned.exact_key(p): row}, {}))
            (ref, logs), (v2, v2_logs) = _legacy_and_v2(a8w4, args, interleaved)
            assert (v2, v2_logs) == (ref, logs), (row, pads)
            res = resolver.resolve(p, a8w4.SEGMENTS)
            stage2 = res.metadata.stage2.keywords
            if row is mxmoe:
                assert res.plan.structure()[0] == (
                    "sort.aux",
                    "quant.a1",
                    "mxmoe.gemm1",
                    "opus.gemm2_mxmoe",
                )
                assert res.metadata.output_aux == "opus" and res.metadata.prequant
                assert "inter_dim_pad" not in stage2
            else:
                assert stage2["inter_dim_pad"] == pads[1]
        args = (2048, 7168, 512, 384, 6, *fp8, ActivationType.Silu, False, 0, 0)
        p = MoeProblem.from_legacy_key(*args, **interleaved, arch=gfx, cu_num=cu_num)
        _patch_lookup(monkeypatch, lambda problem: mxmoe)
        for kwargs, reason in (
            ({"q_dtype_a2": dtypes.bf16}, "q_dtype_a2 other than fp8"),
            ({"input_dtype": dtypes.fp8}, "fp8 input without a1_scale"),
        ):
            declining = MoeProblem.from_legacy_key(
                *args, **interleaved, **kwargs, arch=gfx, cu_num=cu_num
            )
            assert reason in resolver.resolve(declining, a8w4.SEGMENTS).declined
        separated = MoeProblem.from_legacy_key(
            *args, is_shuffled=True, arch=gfx, cu_num=cu_num
        )
        declined = resolver.resolve(separated, a8w4.SEGMENTS).declined
        assert declined.endswith(f": {_FP8_SEPARATED} is not ported"), declined


def test_quant_a1_variants_write_their_scales(monkeypatch):
    from aiter.moev2.segments import quant

    seen = []

    def get_quant(quant_type):
        def run(x, scale=None, quant_dtype=None, num_rows=None, transpose_scale=False):
            seen.append(transpose_scale)
            return x, scale

        return run

    monkeypatch.setattr(quant, "get_quant", get_quant)
    x = torch.zeros(2, 128, dtype=torch.bfloat16)
    for segment in (quant.QuantA1(), quant.QuantA1Transposed()):
        segment.run(QuantType.per_1x128, x, None, dtypes.fp8, None)
        segment.run(QuantType.per_1x128, x.to(dtypes.fp8), x[:, :1], dtypes.fp8, None)
    assert seen == [False, True]


def test_mxfp8_defaults_and_tuned_rows(monkeypatch):
    from aiter.moev2.migration import mxfp8
    from aiter.ops.flydsl.moe_common import GateMode

    def resolve(problem, row=None):
        _patch_lookup(monkeypatch, lambda p: row)
        return resolver.resolve(problem, mxfp8.SEGMENTS)

    # The FlyDSL heuristic (gate/up interleaved: its "_gui" stage 1 reads no other
    # layout) adds the Swiglu bias with fp8 weights too; gate and up separated, w1
    # tagged as not interleaved or not, declined: legacy raises.
    for activation in (ActivationType.Silu, ActivationType.Swiglu):
        res = resolve(
            _mxfp8_problem(
                activation, gate_mode=GateMode.INTERLEAVE, gate_up_interleave=True
            )
        )
        assert res.plan.structure()[0][2] == "flydsl.gemm1"
        kn1 = res.metadata.stage1.keywords["kernelName"]
        assert kn1.startswith("flydsl_moe1_afp8_wfp8") and kn1.endswith("_gui")
        swiglu = activation == ActivationType.Swiglu
        assert res.metadata.has_bias == res.metadata.stage2_has_bias == swiglu
    for layout in ({}, {"gate_up_interleave": False}):
        for activation in (ActivationType.Silu, ActivationType.Swiglu):
            res = resolve(_mxfp8_problem(activation, **layout))
            assert res.plan is None, layout
            assert res.declined.endswith(f": {_FP8_SEPARATED} is not ported"), layout
    # Tuned rows (GLM5, MiniMax-M3): a stage 1 quantizing to fp8 into a layout GEMM2 or
    # a FlyDSL stage 2; the tuned rule adds no Swiglu bias with fp8 weights. Like the
    # heuristic, their "_gui" stage 1 takes interleaved gate/up only.
    interleaved = {"gate_mode": GateMode.INTERLEAVE, "gate_up_interleave": True}
    row = {
        "kernelName1": "flydsl_moe1_afp8_wfp8_bf16_t32x64x256_w4_gui_kw2_fp8",
        "kernelName2": "flydsl_moe2_layout_afp8_wfp8_bf16_t32x128x256_atomic_nt_sbm32",
        "block_m": 32,
        "ksplit": 0,
    }
    res = resolve(_mxfp8_problem(ActivationType.Swiglu, **interleaved), row)
    assert res.plan.source == "tuned"
    assert res.plan.structure()[0][-1] == "flydsl_layout.gemm2"
    assert res.metadata.stage1.keywords["out_dtype"] == "fp8"
    assert not res.metadata.has_bias and not res.metadata.stage2_has_bias
    for separated in ({}, {"gate_up_interleave": False}):
        res = resolve(_mxfp8_problem(ActivationType.Swiglu, **separated), row)
        assert res.plan is None, separated
        assert res.declined.endswith(f": {_FP8_SEPARATED} is not ported"), separated
    row = {
        **row,
        "kernelName1": "flydsl_moe1_afp8_wfp8_bf16_t32x64x256_w2_gui_fp8",
        "kernelName2": "flydsl_moe2_afp8_wfp8_bf16_t32x128x128_atomic_bnt2",
    }
    res = resolve(_mxfp8_problem(ActivationType.Swiglu, **interleaved), row)
    assert res.plan.structure()[0][2:] == ("flydsl.gemm1_q", "flydsl.gemm2")
    assert res.metadata.fuse_quant == "fp8"
    assert not res.metadata.has_bias and not res.metadata.stage2_has_bias


def test_a16wi4_fallback_and_tuned_rows(monkeypatch):
    from aiter.moev2.migration import a16wi4

    def resolve(problem, row=None):
        _patch_lookup(monkeypatch, lambda p: row)
        return resolver.resolve(problem, a16wi4.SEGMENTS)

    # The untuned fallback: one tile per token tier, no split-K, a warning.
    for token, tile_m in ((64, 16), (4096, 32), (16384, 64)):
        res = resolve(_a16wi4_problem(token=token))
        assert " | ".join(res.plan.structure()[0]) == (
            "sort | quant.a1 | flydsl.gemm1 | quant.inter | flydsl.gemm2"
        )
        kn1 = res.metadata.stage1.keywords["kernelName"]
        assert kn1.startswith(f"flydsl_moe1_abf16_wint4_bf16_t{tile_m}x128x128")
        assert res.metadata.block_m == tile_m and res.metadata.ksplit == 0
        assert any("untuned a16wi4 fallback" in m for _, m in res.logs)
    row = {"block_m": 16, "ksplit": 0, "run_1stage": 0}
    row.update(
        kernelName1="flydsl_moe1_abf16_wint4_bf16_t16x64x128",
        kernelName2="flydsl_moe2_abf16_wint4_bf16_t16x128x128_reduce",
    )
    res = resolve(_a16wi4_problem(activation=ActivationType.Situv2), row)
    assert res.metadata.stage2.keywords["kernelName"] == row["kernelName2"]
    assert not res.metadata.has_bias and not res.metadata.stage2_has_bias


def test_mxmoe_bias_flags_follow_the_kernel_names(monkeypatch):
    p = _a4w4_problem(
        token=8, shape=_MXMOE_SHAPE, is_shuffled=True, has_stage2_bias=True
    )
    res = _a4w4_resolve(monkeypatch, p, _MXMOE_ROW)
    assert res.plan.structure()[0][1] == "mxmoe.gemm1_raw"
    assert res.metadata.stage2_has_bias and not res.metadata.has_bias


def test_chosen_kernels_must_agree_on_boundaries(monkeypatch):
    from aiter.moev2.dispatch.buf import Buf
    from aiter.moev2.migration import a8w4

    sorted16 = Buf("sorted", None, block_m=16)
    assert Buf("sorted", None).mismatch(sorted16) is None
    assert "bm=32" in Buf("sorted", None, block_m=32).mismatch(sorted16)

    def boundary(plan, kind):
        return next(b for b in plan.boundaries if b.kind == kind)

    # MXMOE: the stage 1 name fixes the intermediate (fp4 unless FP8OUT), a layout
    # GEMM2 name the intermediate it reads and the sort block (sbm).
    p = _a4w4_problem(token=8, shape=_MXMOE_SHAPE, is_shuffled=True)
    res = _a4w4_resolve(monkeypatch, p, _MXMOE_ROW)
    assert resolver.plan_mismatch(p, res.plan) is None
    assert boundary(res.plan, "sorted").block_m == 16
    assert boundary(res.plan, "inter").fmt.dtype == dtypes.fp4x2
    fp8_in = _MXMOE_ROW["kernelName2"].replace("_afp4_", "_afp8_")
    declined = _a4w4_resolve(monkeypatch, p, {**_MXMOE_ROW, "kernelName2": fp8_in})
    assert declined.plan is None
    assert declined.declined.startswith("the chosen kernels disagree: mxmoe.gemm2")
    assert f"reads inter:{str(dtypes.fp8).removeprefix('torch.')}/" in declined.declined
    sbm32 = _MXMOE_ROW["kernelName2"].replace("_sbm16", "_sbm32")
    # Legacy discards both rows before the check: the inline-sort one, and a plain
    # stage 1 whose sort block is not the GEMM2's sbm.
    res = _a4w4_resolve(monkeypatch, p, {**_MXMOE_ROW, "kernelName2": sbm32})
    assert res.plan.source == "default"
    assert any("inline-sort" in m for _, m in res.logs)
    plain = "flydsl_mxmoe_g1_a4w4_16x128x256_hpf_nt_xcd4"
    row = {**_MXMOE_ROW, "kernelName1": plain, "kernelName2": sbm32}
    res = _a4w4_resolve(monkeypatch, p, row)
    assert res.plan.source == "default"
    assert any("sort block_m=16 and GEMM2" in m for _, m in res.logs)

    # A FlyDSL layout GEMM2 with another sbm than the sort's block_m, declined before
    # any segment builds; an fp8 GEMM2 input renames the GEMM2 for both stages.
    from aiter.moev2.segments import mxfp4

    layout = {
        "block_m": 32,
        "ksplit": 0,
        "run_1stage": 0,
        "kernelName1": "flydsl_moe1_afp4_wfp4_bf16_t32x32x256_w4_fp4",
        "kernelName2": "flydsl_moe2_layout_afp4_wfp4_bf16_t32x128x256_atomic_nt_sbm32",
    }
    sbm64 = {**layout, "kernelName2": layout["kernelName2"].replace("_sbm32", "_sbm64")}

    def no_build(self, p, params):
        raise AssertionError("built")

    with monkeypatch.context() as m:
        m.setattr(mxfp4.FlydslGemm1Layout, "build", no_build)
        m.setattr(mxfp4.FlydslLayoutGemm2, "build", no_build)
        declined = _a4w4_resolve(m, _a4w4_problem(is_shuffled=True), sbm64)
    assert declined.declined == (
        "the chosen kernels disagree: flydsl_layout.gemm2 reads sorted:bm=64, "
        "gets sorted:bm=32"
    )
    p = _a4w4_problem(is_shuffled=True, q_dtype_a2=dtypes.fp8)
    res = _a4w4_resolve(monkeypatch, p, layout)
    assert res.plan.structure()[0][-1] == "flydsl_layout.gemm2"
    assert res.metadata.stage1.keywords["out_dtype"] == "fp8"
    assert boundary(res.plan, "inter").fmt.dtype == dtypes.fp8

    # A FlyDSL stage 1 writes what its layout GEMM2 reads.
    _patch_lookup(
        monkeypatch,
        lambda p: {
            "kernelName1": "flydsl_moe1_afp8_wfp4_bf16_t32x128x256_w4_gui_fp8",
            "kernelName2": "flydsl_moe2_layout_afp8_wfp4_bf16_t32x128x256_reduce_nt_sbm32",
            "block_m": 32,
            "ksplit": 0,
        },
    )
    res = resolver.resolve(_a8w4_problem(**_interleaved()), a8w4.SEGMENTS)
    assert res.plan.structure()[0][-1] == "flydsl_layout.gemm2"
    assert boundary(res.plan, "inter").fmt.dtype == dtypes.fp8

    # Opus stage 1 runs its own block_m, which must be the plan's and the sort's.
    _patch_lookup(
        monkeypatch,
        lambda p: {
            "kernelName1": "opus_moe1_afp8_wfp4_bf16_t64x384_gs_qgb3_aff32_p2_fp8",
            "kernelName2": "opus_moe2_afp8_wfp4_fp8_t64x256x256_sbm64_rbn3584",
            "block_m": 64,
            "ksplit": 0,
        },
    )
    p = _a8w4_problem(**_interleaved())
    plan = resolver.resolve(p, a8w4.SEGMENTS).plan
    assert resolver.plan_mismatch(p, plan) is None
    other = dataclasses.replace(plan, params=plan.params.replace(block_m=32))
    assert resolver.plan_mismatch(p, other) == "opus.gemm1 has block_m=64, the plan 32"
    sort, *rest = plan.segments
    sort = dataclasses.replace(sort, params=Params(block_m=32))
    other = dataclasses.replace(plan, segments=(sort, *rest), params=Params())
    assert resolver.plan_mismatch(p, other) == "opus.gemm1 has block_m=64, sort 32"


def test_claims_split_mxfp4_weights_by_activation_format(monkeypatch):
    from aiter.moev2.migration import a4w4, local
    from aiter.ops.flydsl.moe_common import GateMode

    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx950")
    call = _a4w4_op_call()
    assert a4w4.claims(call)
    fp4 = {"quant_dtype_a": dtypes.fp4x2}
    for change, claimed in (
        # SiTUv2 defaults to bf16 activations, Swiglu at decode sizes too.
        ({"activation": ActivationType.Situv2.value}, False),
        ({"activation": ActivationType.Situv2.value, **fp4}, True),
        ({"activation": ActivationType.Swiglu.value}, False),
        ({"activation": ActivationType.Swiglu.value, **fp4}, True),
        ({"quant_dtype_a": dtypes.fp8}, False),
        ({"bias1": torch.empty(1), "bias2": torch.empty(1)}, True),
        ({"hidden_pad": 64, "intermediate_pad": 64}, True),
        ({"swiglu_limit": 7.0, "beta": 2.0, "linear_beta": 2.0}, True),
        ({"quant_dtype_a2": dtypes.fp8}, True),
        ({"gate_mode": GateMode.INTERLEAVE.value}, False),
        ({"activation": ActivationType.Relu2.value, **fp4}, False),
    ):
        assert a4w4.claims({**call, **change}) == claimed, change


def test_a8w4_claims_weights_relaid_for_gfx942_there_only(monkeypatch):
    """w1 and its scale relaid for the gfx942 a8w4 kernels (tagged
    `a8w4_gfx942_layout`), which read gate and up separated: path a8w4 claims them on
    gfx942; elsewhere, and for any other path, legacy raises for them."""
    from aiter.moev2.migration import a8w4, a16w4, local
    from aiter.ops.flydsl.moe_common import GateMode

    call = {**_a4w4_op_call(), "quant_dtype_a": dtypes.fp8, "w1_scale": torch.empty(1)}
    tagged = dict(call)
    for name in ("w1", "w1_scale"):
        tagged[name] = call[name].clone()
        tagged[name].a8w4_gfx942_layout = True
    relaid = "w1 / w1_scale relaid for the gfx942 a8w4 1-stage ASM kernel"
    call_cache.clear()
    for arch in ("gfx942", "gfx950"):
        monkeypatch.setattr(local, "get_gfx_runtime", lambda arch=arch: arch)
        monkeypatch.setattr(a8w4, "get_gfx_runtime", lambda arch=arch: arch)
        assert a8w4.claims(call), arch
        assert a8w4.why_not(tagged) == (None if arch == "gfx942" else relaid), arch
        bf16 = {**tagged, "quant_dtype_a": dtypes.bf16}
        bf16["activation"] = ActivationType.Situv2.value
        assert a16w4.why_not(bf16) == relaid, arch
    interleaved = {**call, "gate_mode": GateMode.INTERLEAVE.value}
    assert a8w4.why_not(interleaved) is None
    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(a8w4, "get_gfx_runtime", lambda: "gfx942")
    assert a8w4.why_not(interleaved) == "gate/up not separated on gfx942"


def test_a8w4_leaves_legacy_grouped_gfx1250_calls_to_legacy(monkeypatch):
    from aiter.moev2.migration import a8w4, local
    from aiter.moev2.segments import grouped_gfx1250
    from aiter.ops.flydsl.moe_common import GateMode

    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(grouped_gfx1250, "get_gfx_runtime", lambda: "gfx950")
    for name in (
        "AITER_USE_GROUPED_GEMM",
        "GPU_ARCHS",
        "TARGET_ARCH",
        "AITER_GPU_ARCHS",
        "AITER_FORCE_GFX1250",
        "AITER_DISABLE_GROUPED_A8W4",
    ):
        monkeypatch.delenv(name, raising=False)
    call_cache.clear()
    call = {
        **_a4w4_op_call(),
        "quant_dtype_a": dtypes.fp8,
        "gate_mode": GateMode.INTERLEAVE.value,
        "w1_scale": torch.empty(1),
        "w2_scale": torch.empty(1),
    }
    assert a8w4.claims(call)
    monkeypatch.setenv("AITER_USE_GROUPED_GEMM", "1")
    call_cache.clear()
    assert a8w4.claims(call)  # gfx950 alone: the grouped branch returns None
    monkeypatch.setenv("GPU_ARCHS", "gfx950;gfx1250")
    assert a8w4.claims(call)  # read once, until `call_cache.clear()`
    call_cache.clear()
    assert not a8w4.claims(call)
    assert a8w4.why_not(call) == "interleaved gate/up on legacy's grouped gfx1250 path"
    assert a8w4.claims({**call, "gate_mode": GateMode.SEPARATED.value})
    assert a8w4.claims({**call, "w2_scale": None})
    ep = torch.ones(call["w1"].shape[0], dtype=torch.int32)
    assert a8w4.claims({**call, "expert_mask": ep, "doweight_stage1": True})
    # Without tokens the grouped branch returns before refusing that pair.
    no_tokens = {
        "topk_ids": call["topk_ids"][:0],
        "topk_weight": call["topk_weight"][:0],
    }
    assert a8w4.why_not(
        {**call, **no_tokens, "expert_mask": ep, "doweight_stage1": True}
    ) == ("interleaved gate/up on legacy's grouped gfx1250 path")
    assert not a8w4.claims({**call, "expert_mask": ep})
    monkeypatch.delenv("GPU_ARCHS")
    monkeypatch.setattr(grouped_gfx1250, "get_gfx_runtime", lambda: "gfx1250-strict")
    call_cache.clear()
    assert not a8w4.claims(call)
    monkeypatch.setenv("AITER_DISABLE_GROUPED_A8W4", "1")
    call_cache.clear()
    assert a8w4.claims(call)


def test_why_not_names_the_per_path_refusals(monkeypatch):
    from aiter.moev2.migration import a4w4, a16w4, a16w16, local

    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx950")
    call = _a4w4_op_call()
    w1 = call["w1"]
    g1u0 = torch.empty(4, 16, w1.shape[2], dtype=w1.dtype)
    assert a4w4.why_not({**call, "quant_dtype_a": dtypes.fp8}) == (
        f"activations {dtypes.fp8}, not {dtypes.fp4x2}"
    )
    assert a4w4.why_not({**call, "swiglu_limit": 7.0, "beta": 2.0}) is None
    relu2 = {**call, "activation": ActivationType.Relu2.value}
    assert a16w4.why_not(relu2) == f"Relu2 with g1u1 w1 {tuple(w1.shape)}"
    assert a16w4.why_not({**relu2, "w1": g1u0, "bias1": torch.empty(1)}) == (
        "Relu2 with bias or doweight_stage1"
    )
    situv2 = {**call, "activation": ActivationType.Situv2.value, "w1": g1u0}
    assert a16w4.why_not(situv2) == f"w1 {tuple(g1u0.shape)} is not g1u1"
    plain = _a16w16_op_call()
    assert a16w16.why_not({**plain, "beta": 2.0}) == "beta is set"
    assert a16w16.why_not({**plain, "bias1": torch.empty(1)}) == "bias1 is set"
    assert a16w16.why_not({**plain, "hidden_pad": 64}) is None
    # Any valid limit: the segments decline a clamp no kernel applies.
    for activation in (ActivationType.Silu, ActivationType.Swiglu):
        for limit in (3.0, 7.0, math.inf):
            limited = {"activation": activation.value, "swiglu_limit": limit}
            assert a16w16.why_not({**plain, **limited}) is None
    gelu = {**plain, "activation": ActivationType.Gelu.value, "swiglu_limit": 3.0}
    assert a16w16.why_not(gelu) is None


def test_per_1x32_caller_scales_only_where_a_kernel_reads_them(monkeypatch):
    """The per_1x32 paths take num_local_tokens (the sort and the quantization read
    it, the stages the sorted rows) and a caller activation scale only where a kernel
    reads it: fp8 or fp4 activations with their a1_scale. Legacy ignores an a2_scale
    and the a1_scale of activations it quantizes itself or casts to bf16 (todo
    5.103): neither the call nor its key is taken."""
    from aiter.moev2.migration import a4w4, a8w4, a16w4, a16wi4, local, mxfp8

    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx950")
    scale = torch.empty(1)
    call = {**_a4w4_op_call(), "dtype": dtypes.bf16}
    fp4 = torch.empty(2, 32, dtype=dtypes.fp4x2)
    assert a4w4.claims({**call, "num_local_tokens": scale})
    assert a4w4.claims({**call, "hidden_states": fp4, "a1_scale": scale})
    assert a4w4.why_not({**call, "a2_scale": scale}) == (
        "a2_scale, which no per_1x32 kernel reads"
    )
    assert a4w4.why_not({**call, "a1_scale": scale}) == (
        f"a1_scale with {dtypes.bf16} activations into {dtypes.fp4x2}, which no "
        "per_1x32 kernel reads"
    )
    fp4_both = {**call, "hidden_states": fp4, "a1_scale": scale, "a2_scale": scale}
    assert not a4w4.claims(fp4_both)
    fp8 = {**call, "quant_dtype_a": dtypes.fp8, "gate_mode": "interleave"}
    hidden_fp8 = torch.empty(2, 64, dtype=dtypes.fp8)
    assert a8w4.claims({**fp8, "hidden_states": hidden_fp8, "a1_scale": scale})
    assert not a8w4.claims({**fp8, "a1_scale": scale})
    for bf16_call, owner in (
        ({**call, "activation": ActivationType.Situv2.value}, a16w4),
        ({**_a16wi4_op_call(), "dtype": dtypes.bf16}, a16wi4),
    ):
        assert owner.claims({**bf16_call, "num_local_tokens": scale})
        prequantized = {**bf16_call, "hidden_states": hidden_fp8, "a1_scale": scale}
        assert owner.why_not(prequantized) == (
            f"a1_scale with {dtypes.fp8} activations into {dtypes.bf16}, which no "
            "per_1x32 kernel reads"
        )

    def plan_of(path, p):
        res = resolver.resolve(p, path.SEGMENTS)
        if res.plan is None:
            return res.declined
        kernels = [c.params.get("kernel") for c in res.plan.segments]
        return res.plan.structure(), kernels, res.metadata.block_m

    _patch_lookup(monkeypatch, lambda p: None)
    il = _interleaved()
    plain = {
        a4w4: _a4w4_problem(is_shuffled=True),
        a8w4: _a8w4(ActivationType.Silu, is_shuffled=True, **il),
        mxfp8: _mxfp8_problem(**il),
        a16w4: _a16w4_problem(),
        a16wi4: _a16wi4_problem(),
    }
    for path, p in plain.items():
        nlt = p.with_features(add={"num_local_tokens"})
        assert isinstance(plan_of(path, p), tuple), path.NAME
        assert path.takes(nlt) and plan_of(path, nlt) == plan_of(path, p), path.NAME
        assert not path.takes(p.with_features(add={"act_scales"})), path.NAME
        a1 = p.with_features(add={"act_scales", "a1_scale"})
        prequantized = dataclasses.replace(a1, in_dtype=p.act_in.dtype)
        honored = p.act_in.dtype in (dtypes.fp8, dtypes.fp4x2)
        assert not path.takes(a1) and path.takes(prequantized) == honored, path.NAME
        if honored:
            fp_in = dataclasses.replace(p, in_dtype=p.act_in.dtype)
            assert isinstance(plan_of(path, fp_in), tuple), path.NAME
            assert plan_of(path, prequantized) == plan_of(path, fp_in), path.NAME
    # MXMOE's unsorted stage 1 routes the call without a sort, so it cannot drop the
    # rows past num_local_tokens: its row runs after the sort.
    from aiter.moev2.segments.mxfp4 import MxmoeGemm1Unsorted

    p = _a4w4_problem(token=2, shape=_MXMOE_SHAPE, is_shuffled=True)
    allowed = dataclasses.replace(p, call=CallFacts(unsorted_routes=True))
    nlt = allowed.with_features(add={"num_local_tokens"})
    assert MxmoeGemm1Unsorted().accepts(allowed)
    assert "num_local_tokens" in MxmoeGemm1Unsorted().reject_reason(nlt)
    res = _a4w4_resolve(monkeypatch, nlt, _UNSORTED_ROW)
    assert res.plan.structure()[0] == ("sort.aux", "mxmoe.gemm1_raw", "mxmoe.gemm2")


def test_a4w4_tuned_rows_pick_the_mxmoe_and_layout_v2_segments(monkeypatch):
    def legacy_prequant(m):
        # fused_moe_2stages: MXMOE stage 1 with the Opus aux sort, block_m not 16.
        return m.prequant or (m.output_aux == "opus" and m.block_m != 16)

    p = _a4w4_problem(token=8, shape=_MXMOE_SHAPE, is_shuffled=True)
    res = _a4w4_resolve(monkeypatch, p, _MXMOE_ROW)
    # The inline-quant stage 1 quantizes the activations itself: no quant.a1 segment.
    assert res.plan.structure()[0] == ("sort.aux", "mxmoe.gemm1_raw", "mxmoe.gemm2")
    from aiter.moev2.segments.mxfp4 import _mxmoe_input_quantized

    # A name the MXMOE parser rejects stays with mxmoe.gemm1, whose check_row handles it.
    assert _mxmoe_input_quantized(_MXMOE_ROW["kernelName1"] + "_bogus")
    m = res.metadata
    assert (m.block_m, m.output_aux, m.fuse_quant, m.prequant) == (
        16,
        "opus",
        "fp4",
        False,
    )
    # A1 is quantized before stage 1 (quant.a1) where legacy's prequant says so.
    assert ("quant.a1" in res.plan.structure()[0]) is legacy_prequant(m) is False
    # Another block_m: quant.a1 runs, as legacy's override of the recorded False.
    row = dict(
        _MXMOE_ROW,
        block_m=128,
        kernelName1="flydsl_mxmoe_g1_a4w4_128x256x256_xcd4",
        kernelName2="flydsl_moe2_layout_afp4_wfp4_bf16_t128x256x128_reduce_sbm128",
    )
    res = _a4w4_resolve(monkeypatch, p, row)
    assert res.plan.structure()[0] == (
        "sort.aux", "quant.a1", "mxmoe.gemm1", "mxmoe.gemm2"
    )  # fmt: skip
    m = res.metadata
    assert (m.block_m, m.output_aux, m.fuse_quant, m.prequant) == (
        128,
        "opus",
        "fp4",
        False,
    )
    assert ("quant.a1" in res.plan.structure()[0]) is legacy_prequant(m) is True
    row = {
        "block_m": 32,
        "ksplit": 0,
        "run_1stage": 0,
        "kernelName1": "flydsl_moe1_afp4_wfp4_bf16_t32x32x256_w4_fp4",
        "kernelName2": "flydsl_moe2_layout_afp4_wfp4_bf16_t32x128x256_atomic_nt_sbm32",
    }
    res = _a4w4_resolve(monkeypatch, _a4w4_problem(is_shuffled=True), row)
    assert res.plan.structure()[0] == (
        "sort", "quant.a1", "flydsl.gemm1_layout", "flydsl_layout.gemm2"
    )  # fmt: skip
    assert res.metadata.skip_inter_quant and res.metadata.output_aux is False
    # A layout GEMM2 on unquantized activations: the stage 1 would leave quantizing its
    # output to another launch, outside the ops it covers.
    bf16 = {**row, "kernelName2": row["kernelName2"].replace("_afp4_", "_abf16_")}
    res = _a4w4_resolve(monkeypatch, _a4w4_problem(is_shuffled=True), bf16)
    assert res.declined == (
        "layout GEMM2 reads bf16 activations, which this stage 1 does not write"
    )


_DECODE_ROW = {
    "block_m": 32,
    "ksplit": 0,
    "run_1stage": 0,
    "kernelName1": "flydsl_moe1_afp4_wfp4_bf16_t32x64x256_w4_fp4",
    "kernelName2": "flydsl_moe2_layout_afp4_wfp4_bf16_t32x128x256_atomic_nt_sbm32",
}


def _decode_call(tokens=8, **changes):
    call = {
        "hidden_states": torch.empty(tokens, 4096, dtype=dtypes.bf16, device="meta"),
        "topk_ids": torch.empty(tokens, 10, dtype=dtypes.i32, device="meta"),
        "topk_weight": torch.empty(tokens, 10, dtype=dtypes.fp32, device="meta"),
        "w1": torch.empty(512, 1024, 2048, dtype=dtypes.fp4x2, device="meta"),
        "w2": torch.empty(512, 4096, 256, dtype=dtypes.fp4x2, device="meta"),
        "expert_mask": None,
        "num_local_tokens": None,
        "moe_sorting_dispatch_policy": 0,
        "quant_type": QuantType.per_1x32,
    }
    return {**call, **changes}


def test_call_facts_are_what_legacy_reads_on_every_call(monkeypatch):
    from aiter.moev2 import hooks
    from aiter.moev2.migration import local
    from aiter.moev2.segments import sort

    monkeypatch.setattr(sort, "get_gfx_runtime", lambda: "gfx950")
    for name in (
        "AITER_FLYDSL_FORCE_REDUCE",
        "AITER_FLYDSL_STAGE2_FP8",
        "AITER_MXFP4_INTERMEDIATE",
        "AITER_OPUS_STAGE2_FP8",
    ):
        monkeypatch.delenv(name, raising=False)
    call_cache.clear()
    decode = CallFacts(decode_inputs=True, unsorted_routes=True)
    assert local.call_facts(_decode_call()) == decode
    for name, value, fact in (
        ("AITER_FLYDSL_FORCE_REDUCE", "1", {"force_reduce": True}),
        ("AITER_FLYDSL_STAGE2_FP8", "1", {"stage2_fp8": True}),
        ("AITER_MXFP4_INTERMEDIATE", "1", {"mxfp4_intermediate": True}),
        ("AITER_OPUS_STAGE2_FP8", "0", {"opus_stage2_fp8": False}),
    ):
        with monkeypatch.context() as env:
            env.setenv(name, value)
            call_cache.clear()
            facts = local.call_facts(_decode_call())
            assert facts == dataclasses.replace(decode, **fact), name
        call_cache.clear()
    # Stage 2's bf16 output of M x 4096 values passes 4 GiB at M = 2**19.
    for tokens, over in ((2**19 - 1, False), (2**19, True)):
        facts = local.call_facts(_decode_call(tokens))
        assert facts == CallFacts(out_over_4gib=over), tokens
    strided = torch.empty(8, 20, dtype=dtypes.i32, device="meta")[:, ::2]
    for changes in (
        {"topk_weight": torch.empty(8, 10, dtype=dtypes.bf16, device="meta")},
        {"topk_ids": strided},
        {"topk_ids": torch.empty(8, 10, dtype=torch.int64, device="meta")},
        {"hidden_states": torch.empty(8, 2048, dtype=dtypes.bf16, device="meta")},
        {"topk_ids": torch.empty(4, 10, dtype=dtypes.i32, device="meta")},
    ):
        assert not local.call_facts(_decode_call(**changes)).decode_inputs, changes
    assert not local.call_facts(_decode_call(129)).decode_inputs
    with hooks.disable_fused_decode_sort_quant():
        assert not local.call_facts(_decode_call()).decode_inputs
    monkeypatch.setattr(sort, "get_gfx_runtime", lambda: "gfx942")
    assert not local.call_facts(_decode_call()).decode_inputs
    # A GEMM1 that routes the call itself: int32 ids, fp32 weights, both contiguous,
    # no more routes than global experts.
    assert local.call_facts(_decode_call(51)).unsorted_routes
    assert not local.call_facts(_decode_call(52)).unsorted_routes
    mask = torch.empty(1024, dtype=dtypes.i32, device="meta")
    assert local.call_facts(_decode_call(52, expert_mask=mask)).unsorted_routes
    for changes in (
        {"topk_weight": torch.empty(8, 10, dtype=dtypes.bf16, device="meta")},
        {"topk_weight": torch.empty(8, 20, dtype=dtypes.fp32, device="meta")[:, ::2]},
        {"topk_ids": strided},
        {"topk_ids": torch.empty(8, 10, dtype=torch.int64, device="meta")},
    ):
        assert not local.call_facts(_decode_call(**changes)).unsorted_routes, changes


def _fp8_decode_call(tokens=8, hidden=2560, **changes):
    return _decode_call(
        tokens,
        **{
            "hidden_states": torch.empty(
                tokens, hidden, dtype=dtypes.bf16, device="meta"
            ),
            "w1": torch.empty(512, 1280, 2560, dtype=dtypes.fp8, device="meta"),
            "w2": torch.empty(512, 2560, 640, dtype=dtypes.fp8, device="meta"),
            "quant_type": QuantType.per_1x128,
            **changes,
        },
    )


def test_fp8_decode_call_fact_is_what_legacy_reads(monkeypatch):
    """`decode_inputs_fp8`: what `_is_fused_decode_sort_quant_fp8_enabled` reads from
    the call's tensors (bf16 activations of 1 to 320 rows of 2560 values, contiguous
    int32 ids and fp32 weights, gfx950, the kernel not turned off), for a per_1x128
    call only."""
    from aiter.moev2 import hooks
    from aiter.moev2.migration import local
    from aiter.moev2.segments import sort

    monkeypatch.setattr(sort, "get_gfx_runtime", lambda: "gfx950")
    call_cache.clear()
    facts = local.call_facts(_fp8_decode_call())
    assert facts.decode_inputs_fp8 and not facts.decode_inputs
    assert not local.call_facts(_decode_call()).decode_inputs_fp8
    # Read for the calls legacy runs as per_1x128 only (the enum or its value).
    for quant_type, expected in (
        (QuantType.per_128x128, True),
        (int(QuantType.per_1x128), True),
        (QuantType.per_1x32, False),
        (QuantType.per_Token, False),
    ):
        call = _fp8_decode_call(quant_type=quant_type)
        assert local.call_facts(call).decode_inputs_fp8 == expected, quant_type
    for tokens, expected in ((1, True), (320, True), (321, False)):
        assert local.call_facts(_fp8_decode_call(tokens)).decode_inputs_fp8 == expected
    # Strided activations: legacy makes them contiguous before its gate, so the fact
    # holds for them, as for the MXFP4 fused sort.
    hidden = torch.empty(8, 5120, dtype=dtypes.bf16, device="meta")[:, ::2]
    assert local.call_facts(_fp8_decode_call(hidden_states=hidden)).decode_inputs_fp8
    strided = torch.empty(8, 20, dtype=dtypes.i32, device="meta")[:, ::2]
    for changes in (
        {"topk_weight": torch.empty(8, 10, dtype=dtypes.bf16, device="meta")},
        {"topk_ids": strided},
        {"topk_ids": torch.empty(8, 10, dtype=torch.int64, device="meta")},
        {"topk_ids": torch.empty(4, 10, dtype=dtypes.i32, device="meta")},
    ):
        assert not local.call_facts(_fp8_decode_call(**changes)).decode_inputs_fp8
    assert not local.call_facts(_fp8_decode_call(hidden=2048)).decode_inputs_fp8
    # Contiguous activations 8 bytes off 16-byte alignment: the kernel refuses them.
    backing = torch.zeros(8 + 8 * 2560, dtype=dtypes.bf16)
    for offset, expected in ((8, True), (4, False)):
        hidden = backing[offset : offset + 8 * 2560].view(8, 2560)
        call = _fp8_decode_call(hidden_states=hidden)
        assert local.call_facts(call).decode_inputs_fp8 == expected, offset
    with hooks.disable_fused_decode_sort_quant():
        assert not local.call_facts(_fp8_decode_call()).decode_inputs_fp8
    monkeypatch.setattr(sort, "get_gfx_runtime", lambda: "gfx942")
    assert not local.call_facts(_fp8_decode_call()).decode_inputs_fp8
    call_cache.clear()


# The gfx950 Qwen3.8-Flash-Next-FP8 decode row: CK 2-stage, block_m 16, no split-K.
_FP8_DECODE_ROW = {
    "block_m": 16,
    "ksplit": 0,
    "run_1stage": 0,
    "kernelName1": "moe_ck2stages_gemm1_256x16x128x256_1x4_MulABScaleExpertWeightA8W8blkscale_v1_Nswizzle0_Quant4_MulRoutedWeight0_silu_F8_F8_B16",
    "kernelName2": "moe_ck2stages_gemm2_128x16x128x128_1x2_MulABScaleExpertWeightA8W8blkscale_v1_Nswizzle0_Quant4_MulRoutedWeight1_F8_F8_B16",
}


def _fp8_decode_problem(token=8, hidden_pad=0, **kwargs):
    args = (token, 2560, 640, 512, 10, dtypes.bf16, dtypes.fp8, dtypes.fp8)
    args += (QuantType.per_1x128, True, ActivationType.Silu, False, hidden_pad, 0)
    return MoeProblem.from_legacy_key(*args, **kwargs, arch="gfx950", cu_num=256)


def test_the_fp8_call_plan_fuses_the_decode_sort_where_legacy_does(monkeypatch):
    """`resolver.for_call` puts `sort.quant_a1_fp8` in place of `sort` and `quant.a1`
    on a `per_1x128` CK 2-stage plan where legacy's
    `_is_fused_decode_sort_quant_fp8_enabled` passes, and keeps the plan elsewhere."""
    from aiter.moev2.migration import a8w8_blockscale

    def resolve(problem, row=_FP8_DECODE_ROW):
        _patch_lookup(monkeypatch, lambda p: row)
        return resolver.resolve(problem, a8w8_blockscale.SEGMENTS)

    def call_plan(problem, res, **facts):
        return resolver.for_call(
            dataclasses.replace(problem, call=CallFacts(**facts)), res
        )

    def fused(plan):
        return "sort.quant_a1_fp8" in tuple(c.segment.name for c in plan.segments)

    p = _fp8_decode_problem()
    res = resolve(p)
    names = tuple(c.segment.name for c in res.plan.segments)
    assert names[:3] == ("sort", "quant.a1", "ck.gemm1"), names
    # Without the call's tensor facts (or with the MXFP4 ones): unchanged.
    assert call_plan(p, res) is res.plan
    assert call_plan(p, res, decode_inputs=True) is res.plan
    plan = call_plan(p, res, decode_inputs_fp8=True)
    assert tuple(c.segment.name for c in plan.segments) == (
        "sort.quant_a1_fp8",
        *names[2:],
    )
    assert plan.boundaries == res.plan.boundaries[1:]
    first = plan.segments[0]
    assert first.segment.produces(p, first.params).kind == "tokens"
    # Not where legacy's gate fails on the problem or on its plan: a caller block
    # size, EP, split-K, a 1-stage row, a stage 1 other than CK (the asm one reads
    # transposed scales), hidden padding, a caller's a1_scale, another expert count.
    asm_stage1_row = {
        **_FP8_DECODE_ROW,
        "kernelName1": "_ZN5aiter59fmoe_stage1_bf16_pertokenFp8_blockscale_g1u1_16x256_2tg_pf3E",
    }
    for other, row in (
        (_fp8_decode_problem(block_size_M=32), _FP8_DECODE_ROW),
        (_fp8_decode_problem(is_ep=True), _FP8_DECODE_ROW),
        (p, {**_FP8_DECODE_ROW, "ksplit": 2}),
        (p, {**_ROW_1STAGE, "block_m": 16}),
        (p, asm_stage1_row),
        (_fp8_decode_problem(hidden_pad=128), _FP8_DECODE_ROW),
        (_fp8_decode_problem(_has_input_activation_scales=True), _FP8_DECODE_ROW),
    ):
        other_res = resolve(other, row)
        assert not fused(call_plan(other, other_res, decode_inputs_fp8=True)), (
            other,
            row,
        )
    args = (8, 2560, 640, 256, 10, dtypes.bf16, dtypes.fp8, dtypes.fp8)
    args += (QuantType.per_1x128, True, ActivationType.Silu, False, 0, 0)
    e256 = MoeProblem.from_legacy_key(*args, arch="gfx950", cu_num=256)
    assert not fused(call_plan(e256, resolve(e256), decode_inputs_fp8=True))


def test_every_clause_of_the_fp8_decode_gate_decides(monkeypatch):
    """Legacy's fp8 decode gate (`fused_decode_fp8_route`, then
    `_is_fused_decode_sort_quant_fp8_enabled`) passes for the Qwen3.8 decode call on
    its CK 2-stage plan and fails when any one clause fails; v2 shares its route part,
    its plan part (`fused_decode_fp8_config`) and its tensor part."""
    from aiter import fused_moe as legacy
    from aiter.moev2.segments import sort

    monkeypatch.setattr(sort, "get_gfx_runtime", lambda: "gfx950")
    call = _fp8_decode_call()
    route = {
        "global_experts": 512,
        "topk": 10,
        "model_dim": 2560,
        "block_m": 16,
        "arch": None,  # the runtime's (gfx950 here)
    }
    base = {
        "q_dtype_a": dtypes.fp8,
        "q_dtype_w": dtypes.fp8,
        "a1_scale": None,
        "expert_mask": None,
        "run_1stage": False,
        "stage1_is_ck": True,
        "hidden_pad": 0,
        "ksplit": 0,
    }

    def gate(
        hidden_states=call["hidden_states"], quant_type=QuantType.per_1x128, **changes
    ):
        # The quant type rows mirror the call-site contract (the quant type inline,
        # then the route helper); they do not test `_fused_moe_impl`'s own comparison,
        # which op_tests/test_moe_sort_quant_fp8_1x128.py pins with a real call.
        scalars = {**route, **{k: v for k, v in changes.items() if k in route}}
        return (
            quant_type == QuantType.per_1x128
            and legacy.fused_decode_fp8_route(*scalars.values())
            and legacy._is_fused_decode_sort_quant_fp8_enabled(
                hidden_states,
                call["topk_ids"],
                call["topk_weight"],
                **{**base, **{k: v for k, v in changes.items() if k not in route}},
            )
        )

    # Views into one flat buffer: 16 bytes in stays aligned, 8 bytes in does not (the
    # kernel's 16-byte loads refuse it; neither pipeline copies contiguous inputs).
    backing = torch.zeros(8 + 8 * 2560, dtype=dtypes.bf16)
    assert backing.data_ptr() % 16 == 0
    aligned = backing[8:].view(8, 2560)
    misaligned = backing[4 : 4 + 8 * 2560].view(8, 2560)
    assert gate()
    assert gate(ksplit=1)
    assert gate(hidden_states=aligned)
    assert gate(arch="gfx950")
    # A strided view is accepted wherever it starts: it is copied before the kernel.
    assert gate(hidden_states=torch.zeros(8, 5121, dtype=dtypes.bf16)[:, 1:2561])
    for changes in (
        {"global_experts": 256},
        {"topk": 8},
        {"model_dim": 4096},
        {"block_m": 32},
        {"quant_type": QuantType.per_Token},
        {"quant_type": QuantType.per_1x32},
        {"arch": "gfx942"},
        {"hidden_states": misaligned},
        {"q_dtype_a": dtypes.bf16},
        {"q_dtype_w": dtypes.bf16},
        {"a1_scale": torch.empty(1, dtype=dtypes.fp32, device="meta")},
        {"expert_mask": torch.empty(512, dtype=dtypes.i32, device="meta")},
        {"run_1stage": True},
        {"stage1_is_ck": False},
        {"hidden_pad": 128},
        {"ksplit": 2},
    ):
        assert not gate(**changes), changes
    monkeypatch.setattr(legacy, "_fused_decode_sort_quant_disabled", True)
    assert not gate()


@pytest.mark.parametrize("is_ep", [False, True])
def test_the_gfx942_decode_sort_shares_the_fp8_gate(monkeypatch, is_ep):
    """The prebuilt gfx942 kernel passes the same route, call facts and plan gate, also
    with an expert_mask and on a split-K plan; gfx950 refuses it."""
    from aiter.moev2.migration import a8w8_blockscale, local
    from aiter.moev2.segments import sort

    experts = 72 if is_ep else 288
    mask = torch.empty(288, dtype=dtypes.i32, device="meta") if is_ep else None

    def facts(tokens=16, **changes):
        call = {
            "topk_ids": torch.empty(tokens, 8, dtype=dtypes.i32, device="meta"),
            "topk_weight": torch.empty(tokens, 8, dtype=dtypes.fp32, device="meta"),
            "w1": torch.empty(experts, 512, 4096, dtype=dtypes.fp8, device="meta"),
            "w2": torch.empty(experts, 4096, 256, dtype=dtypes.fp8, device="meta"),
            "expert_mask": mask,
            **changes,
        }
        return local.call_facts(
            _fp8_decode_call(tokens, 4096, **call)
        ).decode_inputs_fp8

    def fused(arch, ksplit):
        args = (16, 4096, 256, 288, 8, dtypes.bf16, dtypes.fp8, dtypes.fp8)
        args += (QuantType.per_1x128, True, ActivationType.Silu, False, 0, 0)
        p = MoeProblem.from_legacy_key(*args, is_ep=is_ep, arch=arch, cu_num=304)
        _patch_lookup(monkeypatch, lambda p: {**_FP8_DECODE_ROW, "ksplit": ksplit})
        res = resolver.resolve(p, a8w8_blockscale.SEGMENTS)
        p = dataclasses.replace(p, call=CallFacts(decode_inputs_fp8=True))
        return resolver.for_call(p, res).segments[0].segment.name == "sort.quant_a1_fp8"

    monkeypatch.setattr(sort, "get_gfx_runtime", lambda: "gfx942")
    call_cache.clear()
    assert facts(1) and facts() and facts(moe_sorting_dispatch_policy=2)
    assert not facts(17) and not facts(moe_sorting_dispatch_policy=1)
    assert not facts(num_local_tokens=torch.empty(1, dtype=dtypes.i32, device="meta"))
    if is_ep:
        assert not facts(expert_mask=mask.long())
    for name in ("_USE_CK_MOE_SORTING", "_USE_FLYDSL_MOE_SORTING"):
        with monkeypatch.context() as flag:
            flag.setattr(sort, name, True)
            assert not facts(), name
    for ksplit in (0, 2, 14):
        assert fused("gfx942", ksplit) and not fused("gfx950", ksplit)
    monkeypatch.setattr(sort, "get_gfx_runtime", lambda: "gfx950")
    call_cache.clear()
    assert not facts()
    call_cache.clear()


def test_the_call_plan_fixes_what_legacy_decides_on_every_call(monkeypatch):
    p = _a4w4_problem(token=8, shape=(4096, 512, 512, 10), is_shuffled=True)
    res = _a4w4_resolve(monkeypatch, p, _DECODE_ROW)
    names = ("sort", "quant.a1", "flydsl.gemm1_layout", "flydsl_layout.gemm2")
    assert res.plan.structure()[0] == names

    def call_plan(problem=p, **facts):
        return resolver.for_call(
            dataclasses.replace(problem, call=CallFacts(**facts)), res
        )

    plan = call_plan()
    assert tuple(c.segment.name for c in plan.segments) == names
    assert plan.boundaries == res.plan.boundaries
    assert (plan.params.route_reduce, plan.params.local_topk_ids) == (False, False)
    # The fused decode sort quantizes the activations: one segment for both.
    fused = call_plan(decode_inputs=True)
    assert tuple(c.segment.name for c in fused.segments) == (
        "sort.quant_a1",
        *names[2:],
    )
    assert fused.boundaries == res.plan.boundaries[1:]
    # GEMM1 reads its sorted routing: a side output, at the plan's block_m.
    sorted_buf = buf.Buf("sorted", None, block_m=int(fused.params.block_m))
    assert fused.side_outputs == ((sorted_buf,), ())
    assert fused.segments[0].segment.produces(p, fused.segments[0].params).kind == (
        "tokens"
    )
    # Not where legacy's gate fails on the problem: a caller block size, EP.
    for other in (
        _a4w4_problem(
            token=8, shape=(4096, 512, 512, 10), is_shuffled=True, block_size_M=64
        ),
        _a4w4_problem(
            token=8, shape=(4096, 512, 512, 10), is_shuffled=True, is_ep=True
        ),
    ):
        plan = call_plan(other, decode_inputs=True)
        assert tuple(c.segment.name for c in plan.segments) == names, other
    # Stage 2's mode comes from the facts, not from the environment or the tokens.
    seen = []

    def route_reduce(stage2, token_num, model_dim, **kwargs):
        seen.append(kwargs)
        return True

    monkeypatch.setattr(resolver, "_stage2_runtime_uses_route_reduce", route_reduce)
    monkeypatch.setenv("AITER_FLYDSL_FORCE_REDUCE", "1")
    plan = call_plan(stage2_fp8=True, out_over_4gib=True, decode_inputs=True)
    assert plan.params.route_reduce and plan.segments[0].segment.name == "sort.quant_a1"
    assert seen == [
        {"force_reduce": False, "stage2_fp8": True, "requires_reduce": True}
    ]
    # Only `per_1x32` plans depend on the call.
    from aiter.moev2.migration import a8w8_pt

    _patch_lookup(monkeypatch, lambda problem: None)
    ck = resolver.resolve(_problem(), a8w8_pt.SEGMENTS)
    facts = CallFacts(force_reduce=True, decode_inputs=True)
    assert resolver.for_call(dataclasses.replace(_problem(), call=facts), ck) is ck.plan


_UNSORTED_ROW = {
    **_MXMOE_ROW,
    "kernelName1": "flydsl_mxmoe_g1_a4w4_16x128x256_f16in_hpf_nt_unsorted",
}


def test_an_unsorted_stage_1_row_runs_without_a_sort_where_the_call_allows(
    monkeypatch,
):
    from aiter.moev2.segments.mxfp4 import MxmoeGemm1Raw, MxmoeGemm1Unsorted, mx_inter

    p = _a4w4_problem(token=2, shape=_MXMOE_SHAPE, is_shuffled=True)
    allowed = dataclasses.replace(p, call=CallFacts(unsorted_routes=True))
    fused = ("mxmoe.gemm1_unsorted", "mxmoe.gemm2")
    raw = ("sort.aux", "mxmoe.gemm1_raw", "mxmoe.gemm2")

    def resolve(problem, row=_UNSORTED_ROW):
        return _a4w4_resolve(monkeypatch, problem, row)

    # The facts decide only feasibility: legacy's lookup (no facts) names the same
    # row and logs the same lines.
    res, base = resolve(allowed), resolve(p)
    assert (res.plan.structure()[0], base.plan.structure()[0]) == (fused, raw)
    assert res.logs == base.logs
    assert res.plan.boundaries == (
        buf.Buf("inter", mx_inter("fp4"), rows="expert_sorted", scales="mxmoe"),
    )
    assert res.plan.side_outputs == (
        (buf.Buf("sorted", None, rows="route_blocks", block_m=16),),
    )
    assert "call fact unsorted_routes is not True" in (
        MxmoeGemm1Unsorted().reject_reason(p)
    )
    # The facts change nothing with a GEMM2 that reduces per route, under expert
    # parallelism, or for a row whose stage 1 sorts.
    reduce = {
        **_UNSORTED_ROW,
        "kernelName2": "flydsl_moe2_layout_afp4_wfp4_bf16_t16x128x128_reduce_sbm16",
    }
    ep = _a4w4_problem(token=2, shape=_MXMOE_SHAPE, is_shuffled=True, is_ep=True)
    for problem, row in ((p, reduce), (ep, _UNSORTED_ROW), (p, _MXMOE_ROW)):
        with_facts = dataclasses.replace(problem, call=allowed.call)
        structure = resolve(with_facts, row).plan.structure()
        assert structure == resolve(problem, row).plan.structure(), row
        assert "mxmoe.gemm1_unsorted" not in structure[0], row
    assert resolve(allowed, reduce).plan.structure()[0] == raw
    # The ranking never ends a region with a segment the call facts decide.
    from aiter.moev2.dispatch import ranking

    assert not ranking._shape_free(MxmoeGemm1Unsorted())
    assert ranking._shape_free(MxmoeGemm1Raw())


def test_segment_boundaries_follow_the_op_chain():
    local = ops.chain(_problem())
    sort_quant = ((ops.Op.SORT, ops.Op.QUANT_A1), ["tokens"], "tokens")
    assert ops.span_errors(local, *sort_quant, ["sorted"]) == []
    assert ops.span_errors(local, *sort_quant, []) == [
        "side outputs []; the ops after it read ['sorted'] from the span"
    ]
    unsorted = ((ops.Op.SORT, ops.Op.QUANT_INTER), ["tokens"], "inter")
    assert ops.span_errors(local, *unsorted, ["sorted"]) == []
    # The span's own output shadows its earlier ops' outputs of that kind.
    shadowed = ops.span_errors(local, *unsorted, ["sorted", "inter"])
    assert shadowed == [
        "side outputs ['inter', 'sorted']; the ops after it read ['sorted'] from the span"
    ]
    assert ops.span_errors(
        local,
        (ops.Op.QUANT_A1, ops.Op.QUANT_INTER),
        ["tokens", "sorted", "inter"],
        "inter",
        [],
    ) == ["reads inter, which no op of the span reads from before it"]
    assert ops.span_errors(
        local, (ops.Op.GEMM2, ops.Op.REDUCE), ["inter", "sorted"], "routed_out", []
    ) == ["produces routed_out; REDUCE writes out"]
    assert ops.span_errors(
        local, (ops.Op.GEMM1, ops.Op.ACT), ["tokens"], "inter", []
    ) == ["reads 0 of sorted; the span reads one from before it"]


def test_the_split_fused_decode_gate_matches_legacy(monkeypatch):
    import random

    from aiter.moev2.segments import sort

    monkeypatch.setattr(legacy, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(sort, "get_gfx_runtime", lambda: "gfx950")

    def tensor(rows, cols, dtype, contiguous):
        if contiguous:
            return torch.empty(rows, cols, dtype=dtype, device="meta")
        return torch.empty(cols, rows, dtype=dtype, device="meta").t()

    rng = random.Random(0)

    def pick(passing, *others):
        # Mostly the value that passes, so that every condition is decisive often.
        return passing if rng.random() < 0.85 else rng.choice(others)

    passed = 0
    for _ in range(4000):
        tokens = pick(8, 1, 128, 129)
        topk = pick(10, 11, 8)
        hidden_states = tensor(
            tokens, pick(4096, 2048), pick(dtypes.bf16, dtypes.fp16), pick(True, False)
        )
        topk_ids = tensor(
            pick(tokens, tokens + 1),
            topk,
            pick(dtypes.i32, torch.int64),
            pick(True, False),
        )
        topk_weights = tensor(
            tokens, topk, pick(dtypes.fp32, dtypes.bf16), pick(True, False)
        )
        config = {
            "global_experts": pick(512, 513, 256),
            "block_m": pick(32, 64),
            "quant_type": pick(QuantType.per_1x32, QuantType.per_Token),
            "q_dtype_a": pick(dtypes.fp4x2, dtypes.fp8),
            "q_dtype_w": pick(dtypes.fp4x2, dtypes.fp8),
            "is_g1u1": pick(True, False),
            "need_local_topk_ids": pick(False, True),
            "run_1stage": pick(False, True),
            "stage1_is_flydsl": pick(True, False),
            "hidden_pad": pick(0, 128),
            "ksplit": pick(0, 1, 2),
        }
        activation = pick(ActivationType.Silu, ActivationType.Gelu)
        is_ep = pick(False, True)
        # Legacy copies strided activations before its gate wherever the gate can pass.
        expected = legacy._is_fused_decode_sort_quant_enabled(
            hidden_states.contiguous(),
            topk_ids,
            topk_weights,
            activation=activation,
            expert_mask=torch.empty(1, device="meta") if is_ep else None,
            **config,
        )
        got = sort.fused_decode_inputs(
            hidden_states, topk_ids, topk_weights
        ) and sort.fused_decode_config(
            topk=topk,
            activation=activation.name.lower(),
            is_ep=is_ep,
            **config,
        )
        assert got == expected, (hidden_states, topk_ids, topk_weights, config)
        passed += expected
    assert passed > 50


def test_a4w4_rows_legacy_discards_or_overrides(monkeypatch):
    # Legacy runs the FlyDSL heuristic over a tuned CK row on preshuffled weights.
    ck = {
        "block_m": 32,
        "ksplit": 0,
        "run_1stage": 0,
        "kernelName1": "moe_ck2stages_gemm1_256x32x128x128_1x4_MulABScaleShuffled_v3_Nswizzle0_Quant3_MulRoutedWeight0_silu_FP4X2_FP4X2_B16",
        "kernelName2": "moe_ck2stages_gemm2_256x32x128x128_1x4_MulABScaleShuffled_v3_Nswizzle0_Quant3_MulRoutedWeight1_FP4X2_FP4X2_B16",
    }
    res = _a4w4_resolve(monkeypatch, _a4w4_problem(is_shuffled=True), ck)
    assert res.plan is None and "tuned CK row for shuffled MXFP4" in res.declined
    # An inline-sort row is discarded under _disable_inline_sort; with expert_mask the
    # MXMOE checks discard this BM16 one.
    for kwargs, warning in (
        ({"_disable_inline_sort": True}, "discarding tuned inline-sort config"),
        ({"is_ep": True}, "BM16 MXMOE is not supported under EP yet"),
    ):
        p = _a4w4_problem(token=8, shape=_MXMOE_SHAPE, is_shuffled=True, **kwargs)
        res = _a4w4_resolve(monkeypatch, p, _MXMOE_ROW)
        assert res.plan.structure()[0][2] == "flydsl.gemm1", kwargs
        warnings = [text for level, text in res.logs if level == logging.WARNING]
        assert warning in warnings[0], warnings


_MXMOE_BM128_ROW = {
    "block_m": 128,
    "ksplit": 0,
    "run_1stage": 0,
    "kernelName1": "flydsl_mxmoe_g1_a4w4_128x256x256",
    "kernelName2": "flydsl_moe2_layout_afp4_wfp4_bf16_t128x128x128_atomic_nt_sbm128",
}


def test_a4w4_mxmoe_rows_discarded_as_legacy(monkeypatch):
    def warnings(problem, row):
        res = _a4w4_resolve(monkeypatch, problem, row)
        assert res.plan.structure()[0][2] == "flydsl.gemm1"
        return next(text for level, text in res.logs if level == logging.WARNING)

    inline = _MXMOE_ROW["kernelName1"], _MXMOE_ROW["kernelName2"]
    bm128 = _MXMOE_BM128_ROW["kernelName1"], _MXMOE_BM128_ROW["kernelName2"]
    prefix = "[fused_moe] discarding MXMOE config ({!r}, {!r}): ".format
    p = _a4w4_problem(
        token=8, shape=_MXMOE_SHAPE, is_shuffled=True, _exclude_mxmoe=True
    )
    assert warnings(p, _MXMOE_ROW) == (
        prefix(*inline) + "excluded for this invocation; using default heuristics"
    )
    p = _a4w4_problem(
        token=8, shape=_MXMOE_SHAPE, is_shuffled=True, input_dtype=dtypes.fp4x2
    )
    assert warnings(p, _MXMOE_ROW) == (
        prefix(*inline) + f"inline GEMM1 reads BF16 and cannot accept {dtypes.fp4x2} "
        "input; using default heuristics"
    )
    p = _a4w4_problem(token=4096, shape=(4096, 2048, 288, 8), is_shuffled=True)
    assert warnings(p, {**_MXMOE_BM128_ROW, "block_m": 64}) == (
        prefix(*bm128) + f"sort block_m=64 and GEMM2 {bm128[1]!r} must both match "
        "GEMM1 BM=128; using default heuristics"
    )
    # Under EP, A4W4 MXMOE runs SiTUv2 only.
    p = _a4w4_problem(
        token=4096, shape=(4096, 2048, 288, 8), is_shuffled=True, is_ep=True
    )
    assert warnings(p, _MXMOE_BM128_ROW) == (
        prefix(*bm128) + "MXMOE under EP is only validated for SiTUv2, got "
        f"{ActivationType.Silu}; using default heuristics"
    )


def test_post_reduction_rows_discarded_for_other_layouts(monkeypatch):
    row = {
        "block_m": 256,
        "ksplit": 0,
        "run_1stage": 1,
        "flat": 3,
        "kernelName1": "fmoe_bf16_pertokenMXfp4_g1u1_silu_prefill_1tg_4w_256mx1_128nx1_ps_fp32gate_route",
        "kernelName2": "",
    }
    shape = (8192, 256, 513, 11)
    p = _a4w4_problem(token=8192, shape=shape, is_shuffled=False)
    res = _a4w4_resolve(monkeypatch, p, row)
    assert res.plan.structure()[0][2] == "ck.gemm1"
    warning = (
        "[fused_moe] discarding post-reduction config for incompatible weight "
        "layout; using default heuristics"
    )
    assert res.logs[0] == (logging.WARNING, warning)
    # A SiTUv2 row is discarded too; the default is the legacy CK 2-stage branch.
    situv2 = {"situ_beta": 4.0, "situ_linear_beta": 25.0}
    p = _a4w4_problem(
        token=8192,
        shape=shape,
        is_shuffled=False,
        activation=ActivationType.Situv2,
        **situv2,
    )
    kn1 = row["kernelName1"].replace("_silu_", "_situv2_")
    res = _a4w4_resolve(monkeypatch, p, {**row, "kernelName1": kn1})
    assert res.declined.endswith("CK 2-stage SiTUv2 is not ported")


def test_post_reduction_rows_run_on_their_sort_as_legacy(monkeypatch):
    from aiter.moev2.migration import a4w4

    row = {"block_m": 256, "ksplit": 0, "run_1stage": 1, "flat": 3, "kernelName2": ""}
    kernel = (
        "fmoe_bf16_pertokenMXfp4_g1u1_{}_prefill_1tg_4w_256mx1_128nx1_ps_fp32gate_route"
    )
    situv2 = {
        "situ_beta": DEFAULT_SITUV2_BETA,
        "situ_linear_beta": DEFAULT_SITUV2_LINEAR_BETA,
    }
    for activation, extra in (
        (ActivationType.Silu, {}),
        (ActivationType.Situv2, situv2),
    ):
        args = (8192, 7168, 256, 513, 11, dtypes.bf16, dtypes.fp4x2, dtypes.fp4x2)
        args += (QuantType.per_1x32, True, activation, False, 0, 0)
        kwargs = {"is_shuffled": True, "opus_weights_shuffled": True, **extra}
        p = MoeProblem.from_legacy_key(*args, **kwargs, arch="gfx950", cu_num=256)
        tuned_row = {**row, "kernelName1": kernel.format(activation.name.lower())}
        _both_read(monkeypatch, ({tuned.exact_key(p): tuned_row}, {}))
        _legacy_and_v2(a4w4, args, kwargs)  # legacy loads its tables
        (ref, ref_logs), (v2, v2_logs) = _legacy_and_v2(a4w4, args, kwargs)
        assert v2 == ref and v2_logs == ref_logs, activation
        assert v2["run_1stage"] and v2["flat"] == v2["stage1"]["kw"]["flat"] == 3
        res = resolver.resolve(p, a4w4.SEGMENTS)
        assert res.plan.structure()[0] == ("sort.post_reduce", "asm.fmoe_1stage")
    # A 2-stage structure never reads the post-reduction sort.
    plans = resolver.feasible_plans(p, a4w4.SEGMENTS)[0]
    assert {
        tuple(s.name for s in plan)
        for plan in plans
        if plan[0].name == "sort.post_reduce"
    } == {("sort.post_reduce", "asm.fmoe_1stage")}


def test_the_post_reduction_sort_hands_on_the_output_to_reduce_into():
    from aiter.moev2 import hooks
    from aiter.moev2.execute import executor
    from aiter.moev2.execute.metadata import AsmMoeMode, MOEMetadata
    from aiter.moev2.segments.sort import SortPostReduce
    from aiter.ops.flydsl.moe_common import GateMode

    seen = {}

    def sort(topk_ids, topk_weights, num_experts, model_dim, moebuf_dtype, *args, **kw):
        seen.update(kw)
        empty = torch.empty(0, dtype=torch.int32)
        return empty, empty, empty, empty, kw["output"]

    for output in (None, torch.empty(3, 64, dtype=dtypes.bf16)):
        c = executor.Call(
            args={
                "topk_ids": torch.zeros(3, 2, dtype=torch.int32),
                "topk_weight": torch.ones(3, 2),
                "expert_mask": None,
                "num_local_tokens": None,
                "moe_sorting_dispatch_policy": 0,
                "hidden_states": torch.empty(3, 64, dtype=dtypes.bf16),
                "output": output,
            },
            activation=ActivationType.Silu,
            quant_type=QuantType.per_1x32,
            gate_mode=GateMode.SEPARATED,
            block_size_M=None,
            M=3,
            topk=2,
            E=4,
            model_dim=64,
            inter_dim=32,
            isG1U1=True,
            global_E=4,
            dtype=dtypes.bf16,
        )
        metadata = MOEMetadata(None, None, 256, 0, True, flat=AsmMoeMode.POST_REDUCE)
        run = executor.Run(c, metadata, None, dtypes.fp4x2, block_size_M=256)
        seen.clear()
        with hooks.set_sort_impl(sort):
            SortPostReduce().execute(run, Params())
        # Not accumulated into: the reduction overwrites every row, masked ones too.
        assert seen["accumulate"] is False and seen["output"].shape == (0, 0)
        assert seen["flat"] == AsmMoeMode.POST_REDUCE
        out = run.values["sorted"].out
        assert out.shape == (3, 64) and out.dtype == dtypes.bf16
        assert output is None or out is output


def test_mxfp4_flydsl_rows_discarded_on_weights_not_preshuffled(monkeypatch):
    from aiter.moev2.segments.ck import CkGemm1, CkGemm2

    row = {
        "block_m": 32,
        "ksplit": 0,
        "run_1stage": 0,
        "kernelName1": "flydsl_moe1_afp4_wfp4_bf16_t32x64x256_w4_fp4",
        "kernelName2": "flydsl_moe2_layout_afp4_wfp4_bf16_t32x128x128_reduce_nt_sbm32",
    }
    shape = (4096, 2048, 37, 10)
    p = _a4w4_problem(token=2, shape=shape, is_shuffled=False)
    res = _a4w4_resolve(monkeypatch, p, row)
    assert res.plan.structure()[0][2:] == ("ck.gemm1", "quant.inter", "ck.gemm2")
    warning = (
        f"[fused_moe] discarding FlyDSL tuned config for {p.log_keys()}: its kernels "
        "read preshuffled weights, and w1/w2 are not tagged is_shuffled=True "
        "(weights preshuffled but untagged, e.g. after a tensor copy, are read as "
        "row-major: re-tag them); using default heuristics"
    )
    assert res.logs[0] == (logging.WARNING, warning)
    p = _a4w4_problem(token=2, shape=shape, is_shuffled=True)
    res = _a4w4_resolve(monkeypatch, p, row)
    assert res.metadata.stage1.keywords["kernelName"] == row["kernelName1"]
    assert not any("discarding" in m for _, m in res.logs)
    # Off 256-multiple dims the CK fp4 instances cannot launch on such weights,
    # from a tuned CK row too.
    p = _a4w4_problem(token=16, shape=(3072, 384, 256, 8), is_shuffled=False)
    res = _a4w4_resolve(monkeypatch, p)
    assert res.plan is None
    assert "ck.gemm1, ck.gemm2: no default params" in res.declined
    ck = "moe_ck2stages_gemm{}_256x32x128x128_1x4_MulABScale{}_v3_Nswizzle0_Quant3_"
    ck_row = {
        "block_m": 32,
        "ksplit": 0,
        "run_1stage": 0,
        "kernelName1": ck.format(1, "") + "MulRoutedWeight0_silu_FP4X2_FP4X2_B16",
        "kernelName2": ck.format(2, "ExpertWeight")
        + "MulRoutedWeight1_FP4X2_FP4X2_B16",
    }
    res = _a4w4_resolve(monkeypatch, p, ck_row)
    assert res.plan is None
    assert "ck.gemm1, ck.gemm2: no default params" in res.declined
    for segment, name in ((CkGemm1(), "kernelName1"), (CkGemm2(), "kernelName2")):
        assert segment.check_row(p, ck_row).warning == (
            f"[fused_moe] discarding tuned config {ck_row[name]!r} for "
            f"{p.log_keys()}: the CK fp4 x fp4 instances on weights not preshuffled "
            "need model_dim and inter_dim multiples of 256; using default heuristics"
        )
    p = _a4w4_problem(token=16, shape=(3072, 512, 256, 8), is_shuffled=False)
    res = _a4w4_resolve(monkeypatch, p, ck_row)
    assert res.metadata.stage1.keywords["kernelName"] == ck_row["kernelName1"]


def test_situv2_asm_rows_discarded_on_preshuffled_weights(monkeypatch):
    from aiter.moev2.migration import a16w4

    row = {
        "block_m": 16,
        "ksplit": 0,
        "run_1stage": 1,
        "flat": 1,
        "kernelName1": "_ZN5aiter46fmoe_bf16_pertokenMXfp4_g1u1_flat_situv2_16x32E",
        "kernelName2": "",
    }
    _patch_lookup(monkeypatch, lambda p: row)

    def resolve(**kwargs):
        kwargs = {"situ_beta": 4.0, "situ_linear_beta": 25.0, **kwargs}
        p = _a16w4_problem(token=1, shape=(3584, 384, 896, 16), **kwargs)
        return resolver.resolve(p, a16w4.SEGMENTS)

    res = resolve()
    kn1 = res.metadata.stage1.keywords["kernelName"]
    assert kn1 == "flydsl_moe1_abf16_wfp4_bf16_t32x128x256_w2"
    warning = (
        "[fused_moe] discarding 1-stage SiTUv2 ASM config for preshuffled MXFP4 "
        "weights; using the two-stage layout-compatible path"
    )
    assert res.logs[0] == (logging.WARNING, warning)
    # Legacy raises on a mixed shuffle, and on runtime betas without a shuffle.
    for kwargs in (
        {"opus_weights_shuffled": False},
        {"is_shuffled": False, "situ_beta": 2.0},
    ):
        res = resolve(**kwargs)
        assert res.plan is None and "legacy raises" in res.declined, kwargs
    res = resolve(is_shuffled=False)
    assert res.plan.structure()[0] == ("sort.flat", "asm.fmoe_1stage")
    assert res.metadata.stage1.keywords["kernelName"] == row["kernelName1"]
    assert res.metadata.flat == 1


def test_swiglu_asm_rows_discarded_for_calls_they_cannot_run(monkeypatch):
    from aiter.moev2.migration import a16w4

    row = {
        "block_m": 16,
        "ksplit": 0,
        "run_1stage": 1,
        "flat": 1,
        "kernelName1": "_ZN5aiter53fmoe_bf16_pertokenMXfp4_g1u1_flat_vs_swiglu_oai_16x32E",
        "kernelName2": "",
    }

    def resolve(row, **kwargs):
        _patch_lookup(monkeypatch, lambda p: row)
        p = _a16w4_problem(
            ActivationType.Swiglu, token=1, shape=(6144, 768, 129, 5), **kwargs
        )
        res = resolver.resolve(p, a16w4.SEGMENTS)
        if res.plan is None:
            return res.declined
        warnings = [text for level, text in res.logs if level == logging.WARNING]
        if not warnings:
            return res.plan.structure()[0]
        prefix = f"[fused_moe] discarding SwiGLU OAI 1-stage asm config for {p.log_keys()}: unsupported "
        assert warnings[0].startswith(prefix)
        return warnings[0].removeprefix(prefix)

    flat_1stage = ("sort.flat", "asm.fmoe_1stage")
    assert resolve(row) == flat_1stage
    assert resolve(row, swiglu_limit=7.0) == flat_1stage
    tail = "; using default heuristics"
    assert resolve(row, has_stage1_bias=True) == "per-expert bias" + tail
    # Swiglu's 0 is its 7.0 (`moe_limits.activation_clamp`).
    assert resolve(row, swiglu_limit=0.0) == flat_1stage
    flat2 = "flat=2 (FLAT kernels need flat=1)" + tail
    assert resolve({**row, "flat": 2}) == flat2
    empty = "empty kernelName1 (FLAT kernels need an explicit name)" + tail
    assert resolve({**row, "kernelName1": float("nan")}) == empty
    # Legacy checks a row with other kernel families first; v2 declines it.
    opus = "opus_moe2_afp8_wfp4_fp8_t64x256x256_sbm64_rbn3584"
    assert resolve({**row, "kernelName2": opus}, has_stage1_bias=True).startswith(
        "1-stage row with kernelName1="
    )
    assert resolve({**row, "kernelName2": "Null"}, has_stage1_bias=True) == (
        "per-expert bias" + tail
    )


def test_gfx942_mxfp8_asm_rows_as_legacy(monkeypatch):
    from aiter.moev2.migration import a16w4

    row = {
        "block_m": 32,
        "ksplit": 0,
        "run_1stage": 1,
        "flat": 0,
        "kernelName1": "_ZN5aiter50fmoe_bf16_pertokenMXfp4Fp8_g1u1_novs_situv2_32x256E",
        "kernelName2": "",
    }
    monkeypatch.delenv("AITER_FLYDSL_STAGE2_FP8", raising=False)
    _patch_lookup(monkeypatch, lambda p: row)

    def resolve(activation=ActivationType.Situv2, **kwargs):
        kwargs = {"situ_beta": 4.0, "situ_linear_beta": 25.0, **kwargs}
        p = _a16w4_problem(activation, token=1024, shape=(7168, 512, 896, 16), **kwargs)
        res = resolver.resolve(p, a16w4.SEGMENTS)
        warnings = [text for level, text in res.logs if level == logging.WARNING]
        return p, res, warnings

    # Legacy keeps this row on preshuffled weights, where it discards other SiTUv2
    # ASM rows, and still raises on runtime betas and on a gate/up interleave.
    _, res, warnings = resolve()
    assert warnings == [] and res.plan.source == "tuned"
    for kwargs in ({"situ_beta": 2.0}, {"gate_up_interleave": True}):
        _, res, _ = resolve(**kwargs)
        assert res.plan is None and "legacy raises" in res.declined, kwargs
    # It discards the row for another activation, per-expert bias or stage-2 scatter.
    p, res, warnings = resolve(has_stage1_bias=True)
    assert warnings[0] == (
        "[fused_moe] discarding gfx942 MXFP8 x MXFP4 1-stage asm config for "
        f"{p.log_keys()}: unsupported per-expert bias; using default heuristics"
    )
    assert res.plan.source == "default"
    # Legacy checks a row that also names a stage 2 with its CK-Tile / Opus discards
    # first; v2 declines it.
    _patch_lookup(monkeypatch, lambda p: {**row, "kernelName2": "cktile_a8w4_bm32"})
    _, res, warnings = resolve(has_stage1_bias=True)
    assert warnings == [] and res.plan is None
    shape = (7168, 512, 896, 16)
    for p, why in (
        (_a16w4_problem(ActivationType.Silu, shape=shape), "activation "),
        (_a16w4_problem(shape=shape, has_stage2_scatter=True), "stage2_scatter"),
        (_a16w4_problem(shape=shape), ""),
    ):
        why = f"activation {ActivationType.Silu}" if why == "activation " else why
        assert resolver._gfx942_mxfp8_asm_unsupported(p, row) == why, why
    assert resolver._gfx942_mxfp8_asm_unsupported(p, {**row, "run_1stage": 0}) == ""


STAGE2_FP8_ROW_SWITCHES = ("AITER_FLYDSL_STAGE2_FP8", "AITER_MXFP4_INTERMEDIATE")


@pytest.mark.parametrize("switch", STAGE2_FP8_ROW_SWITCHES)
def test_stage2_fp8_rows_replace_the_main_row_as_legacy(monkeypatch, switch):
    p = _problem(token=131072)
    keys = p.log_keys()
    exact = keys[:7] + (str(p.activation.activation),) + keys[8:]

    def at(tier):
        return exact[:2] + (tier,) + exact[3:]

    main, fp8 = {"kernelName1": "main"}, {"kernelName1": "fp8"}

    def select(primary, fp8_primary, env="1", problem=p):
        for name in STAGE2_FP8_ROW_SWITCHES:
            monkeypatch.setenv(name, env if name == switch else "0")
        _v2_reads(monkeypatch, (primary, {}), (fp8_primary, {}), raw=True)
        logs = []
        return resolver.select_row(problem, logs), logs

    line = f"[fused_moe] {switch}=1: using the stage2 FP8 row for {keys}"
    assert select({at(131072): main}, {at(131072): fp8}) == (
        fp8,
        [(logging.INFO, line)],
    )
    # A row of a smaller token tier does not replace a row of this tier.
    assert select({at(131072): main}, {at(32768): fp8}) == (main, [])
    assert select({at(32768): main}, {at(32768): fp8})[0] == fp8
    assert select({}, {at(32768): fp8})[0] == fp8
    assert select({at(131072): main}, {at(131072): fp8}, env="0") == (main, [])
    # Not with a runtime SiLU limit tag (the limit table's row stands).
    limited = _problem(token=131072, swiglu_limit=7.0)
    assert select({at(131072): main}, {at(131072): fp8}, problem=limited)[0] == main


def test_padded_mxfp4_calls_reuse_the_flat_row_of_the_logical_width(monkeypatch):
    from aiter.moev2.execute.metadata import AsmMoeMode

    monkeypatch.delenv("AITER_FLYDSL_STAGE2_FP8", raising=False)

    def problem(activation=ActivationType.Silu, quant=QuantType.per_1x32, pad=128):
        args = (64, 7168, 512 + pad, 256, 8, dtypes.bf16, dtypes.fp4x2, dtypes.fp4x2)
        args += (quant, True, activation, False, 0, pad)
        return MoeProblem.from_legacy_key(*args, arch="gfx950", cu_num=256)

    def select(p, row):
        keys = p.log_keys()
        logical = keys[:4] + (512,) + keys[5:7] + (str(p.activation.activation),)
        primary = {logical + keys[8:]: row}
        _v2_reads(monkeypatch, (primary, {}), raw=True)
        logs = []
        return resolver.select_row(p, logs), logs

    for flat in (AsmMoeMode.NO_SORT, AsmMoeMode.EMSORT):
        row = {"run_1stage": 1, "flat": int(flat)}
        p = problem()
        line = (
            "[fused_moe] using the FLAT/EMSORT row tuned at inter_dim=512 for "
            f"{p.log_keys()} with intermediate_pad=128"
        )
        assert select(p, row) == (row, [(logging.INFO, line)])
        assert select(problem(ActivationType.Gelu), row)[0] == row
    flat = {"run_1stage": 1, "flat": int(AsmMoeMode.NO_SORT)}
    for p, row in (
        (problem(), {"run_1stage": 1, "flat": int(AsmMoeMode.SORTED)}),
        (problem(), {"run_1stage": 1, "flat": int(AsmMoeMode.POST_REDUCE)}),
        (problem(), {"run_1stage": 0, "flat": int(AsmMoeMode.NO_SORT)}),
        (problem(ActivationType.Swiglu), flat),
        (problem(quant=QuantType.per_Token), flat),
    ):
        assert select(p, row) == (None, [])


def _legacy_and_v2(path, args, kwargs):
    """`((record, logs), (record, logs))` of legacy `get_2stage_cfgs` and of `path` for
    one key; the v2 record is None where it declines."""
    from moe_dispatch import record
    from moe_dispatch.differential import captured_logs

    legacy.get_2stage_cfgs.cache_clear()
    with captured_logs() as legacy_logs:
        ref = legacy.get_2stage_cfgs.__wrapped__(*args, **kwargs)
    with captured_logs() as v2_logs:
        v2 = path.LOCAL.dispatch_record(args, kwargs)
    v2 = None if v2 is None else record.normalize(v2)
    return (record.normalize(ref), legacy_logs), (v2, v2_logs)


_CK_BLOCKSCALE = (
    (
        "moe_ck2stages_gemm1_256x16x128x256_1x4_MulABScaleExpertWeightA8W8blkscale_v1_"
        "Nswizzle0_Quant4_MulRoutedWeight0_silu_F8_F8_B16"
    ),
    (
        "moe_ck2stages_gemm2_256x16x128x256_1x4_MulABScaleExpertWeightA8W8blkscale_v1_"
        "Nswizzle0_Quant4_MulRoutedWeight1_F8_F8_B16"
    ),
)
_ASM_BLOCKSCALE = "_ZN5aiter47fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_32x128E"


def _both_read_limit(monkeypatch, tag, rows):
    """Give legacy's swiglu_limit table and v2's the rows `rows` (`{legacy key: row}`)
    under `tag`, and no others."""
    from aiter.jit.core import AITER_CONFIGS
    from aiter.moev2.dispatch import tuned_table

    columns = tuned.index_columns(False)
    # Merged here, so legacy logs no merge while the caller captures its lines.
    assert AITER_CONFIGS.AITER_CONFIG_FMOE_FILE
    limit_file = AITER_CONFIGS.AITER_CONFIG_FMOE_SWIGLU_LIMIT_FILE
    monkeypatch.setattr(legacy, "cfg_2stages_by_limit_tag", {})
    legacy.cfg_2stages_by_limit_tag[limit_file, tag] = (rows, {})
    held = tuned_table.Table()
    for key, row in rows.items():
        cells = tuned_table.legacy_cells(row, str(key))
        held.cells[tuned_table.legacy_key(columns, key)] = cells
    monkeypatch.setattr(tuned_table, "_default_limit", lambda: {tag: held})


def _outcome(run, *args, **kwargs):
    """`(record, log lines)` of `run(*args, **kwargs)`, the error's record where it
    raises as dispatch does."""
    from moe_dispatch import record
    from moe_dispatch.differential import captured_logs

    with captured_logs() as logs:
        try:
            out = record.normalize(run(*args, **kwargs))
        except (ValueError, NotImplementedError) as error:
            out = record.error_record(error)
    return out, logs


def _clamped_case(case):
    """`(path, arch, args, kwargs, limit row, main row, env)` of a clamped SiLU call."""
    from aiter.moev2.migration import a8w8_blockscale, a8w8_pt, a8w8_ptok

    ck = {"kernelName1": _CK_BLOCKSCALE[0], "kernelName2": _CK_BLOCKSCALE[1]}
    ck |= {"block_m": 16, "ksplit": 0, "run_1stage": 0}
    asm = {"kernelName1": _ASM_BLOCKSCALE, "kernelName2": "", "block_m": 32}
    asm |= {"ksplit": 0, "run_1stage": 1}
    shape = (2048, 768, 128, 8)
    path, arch, quant, limit, main, env = (
        a8w8_blockscale,
        "gfx942",
        "per_1x128",
        ck,
        asm,
        {},
    )
    kwargs = {"swiglu_limit": 7.0, "is_shuffled": True}
    token = 1
    if case == "split_limit_row":
        limit = {**ck, "ksplit": 2}
    elif case == "limit_row_ksplit_1":
        limit = {**ck, "ksplit": 1}
    elif case == "no_limit_row":
        limit = None
    elif case == "ksplit_env":
        limit, main, env = None, None, {"AITER_KSPLIT": "4"}
    elif case == "blockscale_heuristic":
        limit, main, token = None, None, 64
    elif case in ("flydsl_default", "flydsl_default_ep"):
        path, quant, limit, main, token = a8w8_ptok, "per_Token", None, None, 64
        shape = (2048, 192, 128, 8)
        kwargs |= {"is_ep": case == "flydsl_default_ep"}
    elif case == "one_stage_heuristic":
        path, arch, quant, limit, main, token = (
            a8w8_ptok,
            "gfx950",
            "per_Token",
            None,
            None,
            64,
        )
    elif case == "per_tensor":
        path, arch, quant, limit, main, token = (
            a8w8_pt,
            "gfx950",
            "per_Tensor",
            None,
            None,
            64,
        )
    args = (token, *shape, dtypes.bf16, "fp8", "fp8", getattr(QuantType, quant), True)
    args += (ActivationType.Silu, False, 0, 0)
    return path, arch, args, kwargs, limit, main, env


_DISCARD_SPLIT = "it cannot clamp SiLU at 7 (split-K); using default heuristics"
_DISCARD_1STAGE = "its kernels cannot run silu clamped at 7; using default heuristics"


@pytest.mark.parametrize(
    "case, kernel, discarded",
    [
        ("limit_row", _CK_BLOCKSCALE[0], None),
        ("split_limit_row", "", _DISCARD_SPLIT),
        ("limit_row_ksplit_1", _CK_BLOCKSCALE[0], None),
        ("no_limit_row", "", _DISCARD_1STAGE),
        ("ksplit_env", "", None),
        ("blockscale_heuristic", "", None),
        ("flydsl_default", "impl__flydsl_gfx942__16_128_64_False:default:0", None),
        ("flydsl_default_ep", None, None),
        ("one_stage_heuristic", "", None),
        ("per_tensor", "", None),
    ],
)
def test_a_silu_clamp_runs_on_the_kernels_that_apply_it(
    monkeypatch, case, kernel, discarded
):
    """A SiLU clamp (7.0) on the a8w8 paths runs on CK stage 1 without split-K, which
    the segments' caps say clamps it: its swiglu_limit table row, a row whose kernels
    cannot clamp it discarded with a warning (split-K, ASM 1-stage), else the CK
    default; CK hands the clamp to its kernel. Where CK cannot clamp (inter_dim not a
    multiple of 128), a gfx942 per-token call runs the FlyDSL whole graph legacy runs
    there by default, and one under expert parallelism, which legacy runs on neither,
    is declined."""
    from moe_dispatch import arch_sim

    path, arch, args, kwargs, limit, main, env = _clamped_case(case)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with arch_sim.simulated_arch(arch) as (gfx, cu_num):
        args = tuple(dtypes.fp8 if a == "fp8" else a for a in args)
        p = MoeProblem.from_legacy_key(*args, **kwargs, arch=gfx, cu_num=cu_num)
        key = tuned.exact_key(p)
        _both_read(monkeypatch, ({key: main} if main else {}, {}))
        _both_read_limit(monkeypatch, "swiglu_limit=7", {key: limit} if limit else {})
        out, logs = _outcome(path.LOCAL.dispatch_record, args, kwargs)
        res = resolver.resolve(p, path.SEGMENTS)
    discards = [m for _, m in logs if "discarding" in m]
    if discarded is None:
        assert not discards
    else:
        assert len(discards) == 1 and discards[0].endswith(discarded)
    if kernel is None:
        assert out is None
        assert res.declined.startswith("ranking ")
        assert ": ck.gemm1: no default params for " in res.declined
        return
    if kernel.startswith("impl__"):
        assert out["full_impl"]["config"] == kernel.rpartition("__")[2]
        assert [c.segment.name for c in res.plan.segments] == ["impl.whole_graph"]
        return
    stage1 = out["stage1"]
    assert stage1["fn"] == "fused_moe.ck_moe_stage1"
    assert stage1["kw"]["kernelName"] == kernel
    assert stage1["kw"]["swiglu_limit"] == 7.0
    assert stage1["kw"]["splitk"] <= 1 and out["ksplit"] <= 1
    assert not out.get("run_1stage")


def test_the_shipped_swiglu_limit_rows_run_their_kernels_clamped():
    """Every row of the shipped swiglu_limit tables under its limit, in the tuned-key
    variants and with a row count: v2 dispatches it as legacy does (the plan and the
    log lines), and hands CK stage 1 the clamp in its plan (legacy, at the call; the
    FlyDSL whole graph takes it at the call in both)."""
    import pandas as pd
    from moe_dispatch import arch_sim, keys
    from moe_dispatch.differential import as_v2_record

    from aiter.jit.core import AITER_CONFIGS
    from aiter.moev2.migration import a8w8_blockscale, a8w8_ptok

    owners = {QuantType.per_Token: a8w8_ptok, QuantType.per_1x128: a8w8_blockscale}
    archs = ("gfx942", "gfx950")
    checked = collections.Counter()

    def check(arch):
        with arch_sim.simulated_arch(arch) as (gfx, cu_num):
            frame = pd.read_csv(AITER_CONFIGS.AITER_CONFIG_FMOE_SWIGLU_LIMIT_FILE)
            frame = frame[~frame["_tag"].str.endswith(tuned.FLYDSL_FALLBACK_TAG)]
            tables = set(zip(frame["gfx"], frame["cu_num"]))
            assert tables == {arch_sim.ARCHS[a] for a in archs}
            frame = frame[(frame["gfx"] == gfx) & (frame["cu_num"] == cu_num)]
            first_read = True
            for _, row in frame.iterrows():
                limit = float(row["_tag"].removeprefix("swiglu_limit="))
                combo = keys._row_combo(row, dtypes.fp8)
                for variant, extra in itertools.product(
                    keys.TUNED_VARIANTS, ({}, {"has_num_local_tokens": True})
                ):
                    extra = {"swiglu_limit": limit, **extra}
                    key = keys._make_key(
                        "tuned", variant, keys._row_shape(row), combo, extra
                    )
                    args, kwargs = key.args, key.call_kwargs()
                    legacy.get_2stage_cfgs.cache_clear()
                    if first_read:
                        # Legacy logs its first read of the table.
                        _outcome(legacy.get_2stage_cfgs.__wrapped__, *args, **kwargs)
                        first_read = False
                    want, want_logs = _outcome(
                        legacy.get_2stage_cfgs.__wrapped__, *args, **kwargs
                    )
                    path = owners[combo[4]].LOCAL
                    out, logs = _outcome(path.dispatch_record, args, kwargs)
                    if out.get("stage1"):
                        assert out["stage1"]["kw"].pop("swiglu_limit") == limit
                    assert (out, logs) == (as_v2_record(want), want_logs), key.label()
                    checked[gfx, str(combo[4]), "error" in out] += 1

    for arch in archs:
        check(arch)
    assert checked == {
        ("gfx942", "QuantType.per_1x128", False): 186,
        ("gfx942", "QuantType.per_Token", False): 90,
        ("gfx950", "QuantType.per_1x128", False): 312,
    }


def test_main_legacy_rows_against_legacy(monkeypatch):
    """The rows main's legacy added or reaches differently (#7611 logical-width FLAT
    rows, #8211 gfx942 MXFP8 rows, #8669 stage2 FP8 rows), v2 against legacy."""
    from moe_dispatch import arch_sim

    from aiter.moev2.migration import a4w4, a16w4

    fp4 = (dtypes.bf16, dtypes.fp4x2, dtypes.fp4x2, QuantType.per_1x32, True)
    with arch_sim.simulated_arch("gfx950"):
        # A padded call reaches the shipped FLAT row of its logical width; no v2
        # segment takes padding, so v2 declines it and legacy runs that row.
        monkeypatch.delenv("AITER_FLYDSL_STAGE2_FP8", raising=False)
        args = (1, 4096, 256 + 128, 513, 11, *fp4, ActivationType.Silu, False, 0, 128)
        (ref, logs), (v2, _) = _legacy_and_v2(a4w4, args, {})
        assert any(
            "using the FLAT/EMSORT row tuned at inter_dim=256" in m for _, m in logs
        )
        assert ref.get("run_1stage") and v2 is None
        # The stage2 FP8 rows (read through legacy's global), alone and against a main
        # row of a larger token tier.
        configs = pathlib.Path(legacy.__file__).parent / "configs" / "model_configs"
        fp8_table = tuned.read_table(
            str(configs / "qwen3_8_2400b_fp4_tuned_stage2_fp8_fmoe.csv"),
            tuned.index_columns(False),
            False,
        )
        _both_read(monkeypatch, fp8=(fp8_table[0], {}))
        monkeypatch.setenv("AITER_FLYDSL_STAGE2_FP8", "1")
        for token in (8192, 16384, 32768, 65536, 131072):
            args = (token, 8192, 256, 513, 11, *fp4, ActivationType.Silu, False, 0, 0)
            (ref, logs), (v2, v2_logs) = _legacy_and_v2(a4w4, args, {})
            assert any("using the stage2 FP8 row" in m for _, m in logs), token
            assert (v2, v2_logs) == (ref, logs), token
        key = next(k for k in fp8_table[0] if k[2] == 32768)
        main_table = ({key[:2] + (131072,) + key[3:]: fp8_table[0][key]}, {})
        _both_read(monkeypatch, main_table)
        (ref, logs), (v2, v2_logs) = _legacy_and_v2(a4w4, args, {})
        assert not any("using the stage2 FP8 row" in m for _, m in logs)
        assert (v2, v2_logs) == (ref, logs)
    with arch_sim.simulated_arch("gfx942") as (gfx, cu_num):
        # A gfx942 MXFP8 x MXFP4 1-stage row with per-expert bias: discarded.
        monkeypatch.delenv("AITER_FLYDSL_STAGE2_FP8", raising=False)
        args, kwargs = _a16w4_problem(
            token=1024,
            shape=(7168, 512, 896, 16),
            has_stage1_bias=True,
            situ_beta=4.0,
            situ_linear_beta=25.0,
        ).legacy_key()
        p = MoeProblem.from_legacy_key(*args, **kwargs, arch=gfx, cu_num=cu_num)
        row = {
            "block_m": 32,
            "ksplit": 0,
            "run_1stage": 1,
            "flat": 0,
            "xbf16": 0,
            "kernelName1": "_ZN5aiter50fmoe_bf16_pertokenMXfp4Fp8_g1u1_novs_situv2_32x256E",
            "kernelName2": "",
        }
        _both_read(monkeypatch, ({tuned.exact_key(p): row}, {}))
        (ref, logs), (v2, v2_logs) = _legacy_and_v2(a16w4, args, kwargs)
        assert any("discarding gfx942 MXFP8" in m for _, m in logs)
        assert (v2, v2_logs) == (ref, logs)


def test_gfx942_a8w4_rows_against_legacy(monkeypatch):
    """On gfx942 path a8w4 runs the rows of the gfx942 kernels as legacy does, records
    and logs: the `_g942` FlyDSL stage 1 (on `quant.a1`'s activations, or quantizing
    them itself) with the a16w4 stage 2, and the SiTUv2 1-stage ASM. Without such a row
    legacy runs CK or CK-Tile, which have no gfx942 kernel: v2 declines."""
    from moe_dispatch import arch_sim

    from aiter.jit.core import AITER_CONFIGS
    from aiter.moev2.dispatch.ranking_table import A8W4_GFX942
    from aiter.moev2.migration import a8w4

    stage2 = "flydsl_moe2_abf16_wfp4_bf16_t16x256x128_atomic_bnt2_persist"
    flydsl = {"block_m": 16, "ksplit": 0, "run_1stage": 0, "kernelName2": stage2}
    rows = (
        (
            {**flydsl, "kernelName1": "flydsl_moe1_afp8_wfp4_bf16_t16x128x256_g942"},
            ("sort", "quant.a1", "flydsl.gemm1_g942", "flydsl.gemm2"),
        ),
        (
            {
                **flydsl,
                "kernelName1": "flydsl_moe1_afp8_wfp4_bf16_t16x32x256_g942_kw2_qi",
            },
            ("sort", "flydsl.gemm1_g942_qi", "flydsl.gemm2"),
        ),
        (
            {
                "block_m": 32,
                "ksplit": 0,
                "run_1stage": 1,
                "flat": 0,
                "xbf16": 0,
                "kernelName1": (
                    "_ZN5aiter50fmoe_bf16_pertokenMXfp4Fp8_g1u1_novs_situv2_32x256E"
                ),
                "kernelName2": "",
            },
            ("sort", "asm.fmoe_1stage"),
        ),
    )
    monkeypatch.delenv("AITER_FLYDSL_STAGE2_FP8", raising=False)
    # Merged here, so legacy logs no merge while its lines are captured.
    assert AITER_CONFIGS.AITER_CONFIG_FMOE_FILE
    with arch_sim.simulated_arch("gfx942") as (gfx, cu_num):
        args = (256, 3584, 512, 896, 16, dtypes.bf16, dtypes.fp8, dtypes.fp4x2)
        args += (QuantType.per_1x32, True, ActivationType.Situv2, False, 0, 0)
        kwargs = {"is_shuffled": True, "situ_beta": 4.0, "situ_linear_beta": 25.0}
        p = MoeProblem.from_legacy_key(*args, **kwargs, arch=gfx, cu_num=cu_num)
        args, kwargs = p.legacy_key()
        assert a8w4.takes(p)
        for row, structure in rows:
            _both_read(monkeypatch, ({tuned.exact_key(p): row}, {}))
            (ref, logs), (v2, v2_logs) = _legacy_and_v2(a8w4, args, kwargs)
            assert v2 is not None and (v2, v2_logs) == (ref, logs), structure
            res = resolver.resolve(p, a8w4.SEGMENTS)
            assert res.plan.structure()[0] == structure
        _both_read(monkeypatch, ({}, {}))
        (ref, _), (v2, _) = _legacy_and_v2(a8w4, args, kwargs)
        assert ref["stage1"]["fn"] == "fused_moe.ck_moe_stage1" and v2 is None
        declined = resolver.resolve(p, a8w4.SEGMENTS).declined
        assert declined.endswith(f"{A8W4_GFX942} is not ported"), declined
        # The gfx942 kernels read gate and up separated only.
        interleaved = MoeProblem.from_legacy_key(
            *args, **{**kwargs, **_interleaved()}, arch=gfx, cu_num=cu_num
        )
        assert not a8w4.takes(interleaved)


def test_gfx942_a8w4_stage1_writes_the_stage2_input():
    """The `_g942` stage 1 allocates and returns the a16w4 stage 2's bf16 input,
    unquantized; it checks the inputs as legacy does before its launch."""
    from aiter.moev2.execute.metadata import MOEMetadata
    from aiter.moev2.segments import mxfp4, quant
    from aiter.moev2.segments.flydsl import (
        _flydsl_stage1_wrapper,
        _is_a8w4_gfx942_stage1,
    )

    g942 = functools.partial(
        _flydsl_stage1_wrapper,
        kernelName="flydsl_moe1_afp8_wfp4_bf16_t16x128x256_g942",
    )
    gui = functools.partial(
        _flydsl_stage1_wrapper,
        kernelName="flydsl_moe1_afp8_wfp4_bf16_t32x128x256_w2_gui",
    )
    assert _is_a8w4_gfx942_stage1(g942) and not _is_a8w4_gfx942_stage1(gui)
    inter = torch.empty(32, 8, dtype=dtypes.bf16)
    run = types.SimpleNamespace(
        c=types.SimpleNamespace(topk=2, inter_dim=8),
        metadata=MOEMetadata(g942, None, 16, 0),
        token_num=4,
        stage1_func=_flydsl_stage1_wrapper,
        values={
            "sorted": types.SimpleNamespace(m_indices=None),
            "inter": (inter, None),
        },
    )
    quant.inter_from_stage1(run, torch.empty(1))
    assert run.values["inter"][0] is inter and run.values["inter"][1] is None
    w1 = torch.empty(4, 32, 32, dtype=dtypes.fp4x2)
    w1_scale = torch.empty(4, 32, 2, dtype=torch.uint8)
    run.c = {
        "w1": w1,
        "w1_scale": w1_scale,
        "hidden_states": torch.empty(2, 64, dtype=dtypes.bf16),
    }
    with pytest.raises(ValueError, match="a8w4_gfx942_layout"):
        mxfp4.FlydslGemm1Gfx942().check_call(run)
    w1.a8w4_gfx942_layout = w1_scale.a8w4_gfx942_layout = True
    mxfp4.FlydslGemm1Gfx942().check_call(run)


def test_activation_clamp_reads_the_limit_per_activation():
    from aiter.ops.moe_limits import activation_clamp, caller_swiglu_limit

    silu, swiglu = ActivationType.Silu, ActivationType.Swiglu
    limits = (None, 0, 3, 7, math.inf)
    assert [activation_clamp(silu, v) for v in limits] == [None, None, 3, 7, None]
    assert [activation_clamp(swiglu, v) for v in limits] == [7, 7, 3, 7, None]
    for activation in (silu, swiglu):
        assert activation_clamp(activation, 3.0, g1u1=False) is None
        for bad in (-1.0, math.nan):
            with pytest.raises(ValueError, match="swiglu_limit must be non-negative"):
                activation_clamp(activation, bad)
        for clamp in (None, 3.0, 7.0):
            again = activation_clamp(activation, caller_swiglu_limit(activation, clamp))
            assert again == clamp
    assert activation_clamp(ActivationType.Gelu, -1.0) is None


def test_prologue_hands_the_kernels_the_calls_clamp():
    from aiter.moev2.execute import executor
    from aiter.moev2.policy import quant_remap

    call = _a4w4_op_call()

    def limit(**kwargs):
        return executor.prologue({**call, **kwargs}, quant_remap)["swiglu_limit"]

    assert limit(swiglu_limit=7) == 7.0 and type(limit(swiglu_limit=7)) is float
    for value in (None, 0, math.inf):
        assert limit(swiglu_limit=value) is None
    swiglu = ActivationType.Swiglu.value
    for value, want in ((None, 7.0), (0, 7.0), (3, 3.0), (math.inf, math.inf)):
        assert limit(activation=swiglu, swiglu_limit=value) == want
    assert limit(activation=ActivationType.Gelu.value, swiglu_limit=-1.0) is None
    for activation in (ActivationType.Silu, ActivationType.Swiglu):
        with pytest.raises(ValueError, match="swiglu_limit must be non-negative"):
            limit(activation=activation.value, swiglu_limit=-1.0)


def test_prologue_with_a_shared_derive_is_the_calls_own():
    """The `derive` of one call of a signature prepares another as its own prologue
    does: M, the expert mask, the activation layout and the output stay per call."""
    from aiter.moev2.dispatch import call_cache
    from aiter.moev2.execute import executor
    from aiter.moev2.policy import quant_remap

    first = {
        **_a4w4_op_call(),
        "hidden_states": torch.empty(4, 64, dtype=dtypes.bf16),
        "topk_weight": torch.empty(4, 2),
        "topk_ids": torch.zeros(4, 2, dtype=torch.int32),
        "expert_mask": torch.ones(4),
        "swiglu_limit": 7,
    }
    call = {
        **first,
        "hidden_states": torch.empty(3, 128, dtype=dtypes.bf16)[:, ::2],
        "topk_weight": torch.empty(3, 2),
        "topk_ids": torch.zeros(3, 2, dtype=torch.int32),
        # Six routes over five experts, like the first call's eight over four: too many
        # for `CallFacts.unsorted_routes`, which the signature keys.
        "expert_mask": torch.ones(5),
    }
    assert call_cache.signature(call, "op") == call_cache.signature(first, "op")
    derived = executor.derive(first, quant_remap)
    for prepare in (False, True):
        own = executor.prologue(call, quant_remap, prepare=prepare)
        shared = executor.prologue(call, quant_remap, prepare=prepare, derived=derived)
        assert own.derived == derived
        assert dataclasses.replace(own, args=None) == dataclasses.replace(
            shared, args=None
        )
        assert (shared.M, shared.global_E, shared["swiglu_limit"]) == (3, 5, 7.0)
        hidden = shared["hidden_states"]
        assert hidden.is_contiguous() == prepare
        assert own["hidden_states"].is_contiguous() == prepare
    with pytest.raises(RuntimeError, match="output mismatch"):
        executor.prologue(
            {**call, "output": torch.empty(2, 64, dtype=dtypes.bf16)},
            quant_remap,
            derived=derived,
        )


class _FallbackCall(dict):
    quant_type = QuantType.per_1x32
    gate_mode = None
    derived = None

    def __init__(self, block_size_M=None):
        super().__init__(hidden_states=torch.empty(1, 1))
        self.block_size_M = block_size_M

    def __missing__(self, name):
        return None


def _stub_peeks(monkeypatch, local, peeks):
    """`_peek_key` answers from `peeks`, keyed on the fallback flag the kwargs set."""

    def peek_key(self, args, kwargs, arch, cu_num, token, cells=None):
        assert cells is None
        flag = next(
            (k for k in ("_exclude_mxmoe", "_disable_inline_sort") if kwargs.get(k)),
            None,
        )
        result = peeks[flag]
        if isinstance(result, int):
            stage1 = functools.partial(local._mxfp4_a4w4_stage1_fw)
            result = types.SimpleNamespace(
                metadata=types.SimpleNamespace(
                    stage1=stage1, stage2=None, block_m=result
                )
            )
        return result

    monkeypatch.setattr(local.LocalDispatch, "_peek_key", peek_key)


def test_a4w4_mxmoe_block_override_resolves_again_without_mxmoe(monkeypatch):
    from aiter.moev2 import paths
    from aiter.moev2.migration import a4w4, local

    checked = []
    monkeypatch.setattr(
        local, "_is_mxfp4_inline_sort", lambda m: checked.append(m.block_m) and False
    )
    kwargs = {"_exclude_mxmoe": False}
    warning = (
        "[fused_moe] MXMOE pair is unsupported (block_size_M=32 differs from "
        "configured BM=128); using default heuristics"
    )

    def fallbacks(block_size_M):
        call = _FallbackCall(block_size_M)
        got = a4w4.LOCAL._mxfp4_fallbacks(
            (), tuple(kwargs.items()), "gfx950", 256, 32, block_size_M
        )
        return [(k, w(call)) for k, w in got]

    # The fallback key's row goes on to the inline-sort check only where its block
    # size matches; `run` raises where it still differs (64).
    for fallback, inline_checked in ((32, [128, 32]), (64, [128])):
        checked.clear()
        _stub_peeks(monkeypatch, local, {None: 128, "_exclude_mxmoe": fallback})
        assert fallbacks(32) == [({"_exclude_mxmoe": True}, warning)]
        assert checked == inline_checked
    # The caller's block size matches, or the caller gives none: no fallback.
    for block_size_M in (128, None):
        assert fallbacks(block_size_M) == []
    # A fallback key v2 declines sends the call back before anything is logged.
    _stub_peeks(monkeypatch, local, {None: 128, "_exclude_mxmoe": paths.DECLINED})
    got = a4w4.LOCAL._mxfp4_fallbacks((), tuple(kwargs.items()), "gfx950", 256, 32, 32)
    assert got is None


def test_an_mxmoe_opus_row_the_call_cannot_run_resolves_again_without_mxmoe(
    monkeypatch,
):
    """An MXMOE stage 1 with an Opus stage 2 is checked against the call first, as
    legacy's `_mxmoe_opus_call_unsupported` checks it (its block size, weight tags,
    scales, ...): where it cannot run, the key is resolved again without MXMOE, with or
    without a caller's block size; otherwise the row runs."""
    from aiter.moev2 import paths
    from aiter.moev2.migration import a8w4, local
    from aiter.ops.opus import moe_stage2_a8w4

    kernel2 = "opus_moe2_afp8_wfp4_fp8_t64x256x256_sbm64_rbn3072"
    opus = types.SimpleNamespace(
        metadata=types.SimpleNamespace(
            stage1=functools.partial(local._mxfp4_a4w4_stage1_fw),
            stage2=functools.partial(
                moe_stage2_a8w4.opus_a8w4_stage2_wrapper, kernelName=kernel2
            ),
            block_m=64,
        )
    )
    reasons = iter(("both weights must be marked is_shuffled=True", ""))
    monkeypatch.setattr(
        local, "_mxmoe_opus_call_unsupported", lambda *a, **k: next(reasons)
    )
    for block_size_M in (None, 32):
        _stub_peeks(monkeypatch, local, {None: opus, "_exclude_mxmoe": 32})
        got = a8w4.LOCAL._mxfp4_fallbacks((), (), "gfx950", 256, 32, block_size_M)
        assert [k for k, _ in got] == [{"_exclude_mxmoe": True}]
    reasons = iter(("both weights must be marked is_shuffled=True", ""))
    warning = got[0][1]
    assert warning(_FallbackCall()) == (
        "[fused_moe] MXMOE pair is unsupported (both weights must be marked "
        "is_shuffled=True); using default heuristics"
    )
    assert warning(_FallbackCall()) == ""
    _stub_peeks(monkeypatch, local, {None: opus, "_exclude_mxmoe": paths.DECLINED})
    assert a8w4.LOCAL._mxfp4_fallbacks((), (), "gfx950", 256, 32, None) is None


def test_a4w4_inline_sort_fallback_resolves_again_without_inline_sort(monkeypatch):
    from aiter.moev2 import paths
    from aiter.moev2.migration import a4w4, local

    reasons = []

    def unsupported(metadata, *args, **kwargs):
        reasons.append(metadata.block_m)
        return reason

    monkeypatch.setattr(local, "_is_mxfp4_inline_sort", lambda metadata: True)
    monkeypatch.setattr(local, "_mxfp4_inline_sort_unsupported", unsupported)
    key = ((), (("_disable_inline_sort", False),), "gfx950", 256, 32, None)
    fallbacks = a4w4.LOCAL._mxfp4_fallbacks
    _stub_peeks(monkeypatch, local, {None: 16, "_disable_inline_sort": 32})
    got = fallbacks(*key)
    # The check (a JIT probe) waits for `run`, after the first lookup has logged.
    assert [k for k, _ in got] == [{"_disable_inline_sort": True}] and reasons == []
    reason = "x"
    assert got[0][1](_FallbackCall()) == (
        "[fused_moe] inline-sort config is unsupported (x); using default heuristics"
    )
    reason = ""
    assert got[0][1](_FallbackCall()) == "" and reasons == [16, 16]
    # A fallback key v2 declines sends the call back, whether or not the row runs.
    _stub_peeks(monkeypatch, local, {None: 16, "_disable_inline_sort": paths.DECLINED})
    assert fallbacks(*key) is None
    assert reasons == [16, 16]


def test_a4w4_run_warns_then_dispatches_the_fallback_key(monkeypatch, caplog):
    from aiter.moev2 import paths
    from aiter.moev2.migration import a4w4, local

    preview, c = _FallbackCall(32), _FallbackCall(32)
    prepares, checked = [], []

    def prologue(call, remap, *, prepare=True, derived=None):
        prepares.append(prepare)
        return c if prepare else preview

    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(local, "get_cu_num", lambda: 256)
    monkeypatch.setattr(local.executor, "prologue", prologue)
    monkeypatch.setattr(local.executor, "a16w4_unsupported", lambda c, q: None)
    monkeypatch.setattr(local, "call_facts", lambda call: CallFacts())
    key = {"_exclude_mxmoe": False}  # `dispatch_key` always sets it
    monkeypatch.setattr(local.api, "dispatch_key", lambda c, *_: ((), key, None))
    warning = "[fused_moe] MXMOE pair is unsupported (r); using default heuristics"
    fallbacks = [
        (
            {**key, "_disable_inline_sort": True},
            lambda call: checked.append(call) or local.logger.warning("check") or "",
        ),
        ({**key, "_exclude_mxmoe": True}, lambda call: warning),
    ]
    monkeypatch.setattr(
        a4w4.LOCAL,
        "mxfp4_fallbacks",
        lambda *key: checked.append(key[-2]) or fallbacks,
    )

    def dispatch(args, kwargs, arch, cu_num, token, emit=True, cells=None):
        assert cells is None
        kwargs = {k: v for k, v in kwargs if v}
        if emit:
            local.logger.warning(f"lookup {kwargs}")
        block_m = 64 if kwargs.get("_exclude_mxmoe") else 128
        metadata = types.SimpleNamespace(block_m=block_m, run_1stage=False, stage1=None)
        return types.SimpleNamespace(metadata=metadata, plan=None), None

    monkeypatch.setattr(a4w4.LOCAL, "dispatch", dispatch)
    # caplog listens on the root logger; aiter's logger does not propagate.
    monkeypatch.setattr(logging.getLogger("aiter"), "propagate", True)
    with (
        caplog.at_level(logging.WARNING, logger="aiter"),
        pytest.raises(NotImplementedError) as e,
    ):
        a4w4.LOCAL.run({})
    assert caplog.messages == [
        "lookup {}", "check", warning, "lookup {'_exclude_mxmoe': True}"
    ]  # fmt: skip
    assert str(e.value) == (
        "No fallback backend supports block_size_M=32; resolved backend requires "
        "block_m=64"
    )
    # The fallbacks are decided on the preview's block size; the warnings read the
    # prepared call.
    assert checked[0] == 32 and checked[1] is c and prepares == [False, True]
    # Only the MXMOE fallback checks the block size, not the inline-sort one.
    caplog.clear()
    inline = (
        "[fused_moe] inline-sort config is unsupported (r); using default heuristics"
    )
    fallbacks[:] = [({**key, "_disable_inline_sort": True}, lambda call: inline)]
    monkeypatch.setattr(local.executor, "run", lambda *a, **kw: "ran")
    for block_size_M in (None, 32):
        caplog.clear()
        c.block_size_M = block_size_M
        with caplog.at_level(logging.WARNING, logger="aiter"):
            assert a4w4.LOCAL.run({}) == "ran"
        assert caplog.messages == [
            "lookup {}", inline, "lookup {'_disable_inline_sort': True}"
        ]  # fmt: skip
    c.block_size_M = 32
    # A declined fallback key sends the call back before anything is logged or the
    # prologue prepares the call.
    caplog.clear()
    prepares.clear()
    monkeypatch.setattr(a4w4.LOCAL, "mxfp4_fallbacks", lambda *a: None)
    with caplog.at_level(logging.WARNING, logger="aiter"):
        assert a4w4.LOCAL.run({}) is paths.DECLINED
    assert caplog.messages == [] and prepares == [False]


def test_a4w4_mxmoe_fallback_key_resolves_without_the_row(monkeypatch):
    from aiter.moev2.migration import a4w4, local

    _patch_lookup(monkeypatch, lambda p: _MXMOE_BM128_ROW)
    monkeypatch.setattr(
        local.api,
        "problem_from_key",
        lambda args, kwargs, *_: _a4w4_problem(
            token=4096, shape=(4096, 2048, 288, 8), is_shuffled=True, **kwargs
        ),
    )
    dispatch = local.LocalDispatch(a4w4.SEGMENTS, a4w4.LOCAL.takes)
    first = dispatch._peek_key((), {}, "gfx950", 256, 4096)
    assert first.plan.structure()[0][2] == "mxmoe.gemm1"
    assert first.metadata.block_m == 128
    got = dispatch._mxfp4_fallbacks((), (), "gfx950", 256, 4096, 32)
    assert [k for k, _ in got] == [{"_exclude_mxmoe": True}]
    fallback = dispatch._peek_key((), got[0][0], "gfx950", 256, 4096)
    assert fallback.plan.structure()[0][2] == "flydsl.gemm1"
    assert fallback.logs[0][1].endswith(
        "excluded for this invocation; using default heuristics"
    )
    dispatch = local.LocalDispatch(
        a4w4.SEGMENTS, lambda p: a4w4.LOCAL.takes(p) and not p.extras
    )
    assert dispatch._mxfp4_fallbacks((), (), "gfx950", 256, 4096, 32) is None


def test_a4w4_fallbacks_are_resolved_once_per_key(monkeypatch):
    from aiter.moev2.migration import a4w4, local

    peeks = []
    monkeypatch.setattr(local, "_is_mxfp4_inline_sort", lambda m: False)
    _stub_peeks(monkeypatch, local, {None: 128, "_exclude_mxmoe": 32})
    stub = local.LocalDispatch._peek_key
    monkeypatch.setattr(
        local.LocalDispatch,
        "_peek_key",
        lambda self, *a: peeks.append(a[1]) or stub(self, *a),
    )
    dispatch = local.LocalDispatch(a4w4.SEGMENTS, a4w4.LOCAL.takes)
    key = ((), (("_exclude_mxmoe", False),), "gfx950", 256, 32)
    got = dispatch.mxfp4_fallbacks(*key, 32)
    assert [k for k, _ in got] == [{"_exclude_mxmoe": True}] and len(peeks) == 2
    assert dispatch.mxfp4_fallbacks(*key, 32) is got and len(peeks) == 2
    assert dispatch.mxfp4_fallbacks(*key, 128) == () and len(peeks) == 3
    tuned.clear_cache()
    again = dispatch.mxfp4_fallbacks(*key, 32)
    assert again is not got and [k for k, _ in again] == [k for k, _ in got]
    assert len(peeks) == 5


def test_the_relookup_ignores_disable_inline_sort(monkeypatch):
    from aiter.moev2.migration import a4w4

    seen = []
    monkeypatch.setattr(
        a4w4.LOCAL, "resolve", lambda p, relookup, cells: seen.append(p)
    )
    p = _a4w4_problem(_disable_inline_sort=True, config_file="/tmp/t.csv")
    a4w4.LOCAL._relookup(p, 128, None)
    assert dict(seen[0].extras) == {"tuned_table": "/tmp/t.csv"}


def test_the_prologue_reads_block_size_M_0_as_unset():
    # As `_fused_moe_impl`: callers such as CommFusedMoeRuntime.run pass 0 directly.
    from aiter.moev2.execute import executor
    from aiter.moev2.policy import quant_remap

    def block_size_M(value):
        call = {**_per_tensor_op_call(), "block_size_M": value}
        return executor.prologue(call, quant_remap, prepare=False).block_size_M

    assert [block_size_M(v) for v in (0, -1, 32)] == [None, None, 32]


# 3.7 FHMoE


def test_fhmoe_helpers_moved_verbatim():
    import aiter.fhmoe as legacy_fhmoe
    from aiter.moev2.segments import flydsl_fhmoe

    for name in (
        "_validate_fhmoe_contract",
        "_dtype_name",
        "_flydsl_fhmoe_stage1_wrapper",
        "_flydsl_fhmoe_stage2_wrapper",
        "_validate_fhmoe_metadata_consistency",
        "_is_fhmoe_metadata_compatible",
        "_is_dsv4_i384_metadata",
        "_valid_fhmoe_kernel_geometry",
        "_config_has_mxfp8_fhmoe_geometry",
        "_config_has_mxfp8_fhmoe_contract",
        "_is_dsv4_i384_fhmoe_contract",
    ):
        assert getattr(legacy_fhmoe, name) is getattr(flydsl_fhmoe, name), name


def test_only_the_fhmoe_path_takes_shared_expert_keys():
    from aiter.moev2.migration import fhmoe
    from aiter.ops.flydsl.moe_common import GateMode

    interleave = {"gate_mode": GateMode.INTERLEAVE}
    a1_scale = {"has_activation_scales": True, "_has_input_activation_scales": True}
    taken = (
        _a4w4_problem(),
        _a8w4_problem(**interleave),
        _mxfp8_problem(**interleave),
        _a8w4_problem(swiglu_limit=7.0, **interleave),
        dataclasses.replace(
            _a4w4_problem(),
            layout=dataclasses.replace(
                _a4w4_problem().layout, hidden_pad=64, intermediate_pad=64
            ),
        ),
        _a4w4_problem(has_num_local_tokens=True),
        _a8w4_problem(input_dtype=dtypes.fp8, **a1_scale, **interleave),
        _mxfp8_problem(input_dtype=dtypes.fp8, **a1_scale, **interleave),
        _a4w4_problem(input_dtype=dtypes.fp4x2, **a1_scale),
    )
    # Outside the `fhmoe_` contract or its activation formats, with scales no kernel
    # reads, or fp8 hidden states without activation scales (legacy aborts).
    not_taken = (
        _a8w4_problem(),
        _mxfp8_problem(),
        _a4w4_problem(activation=ActivationType.Swiglu),
        _a4w4_problem(is_ep=True),
        _a4w4_problem(has_stage1_bias=True),
        _problem(quant=QuantType.per_Token),
        _a4w4_problem(input_dtype=dtypes.fp8),
        _a4w4_problem(has_activation_scales=True),
        _a4w4_problem(**a1_scale),
        _a4w4_problem(input_dtype=dtypes.fp8, **a1_scale),
        _a4w4_problem(doweight=True),
    )
    modules = _local_path_modules() + [fhmoe]
    for p in taken:
        assert [m.NAME for m in modules if m.takes(api.fhmoe_problem(p))] == ["fhmoe"]
        assert not fhmoe.takes(p)
    for p in not_taken:
        assert not any(m.takes(api.fhmoe_problem(p)) for m in modules), p


def test_fhmoe_stages_run_the_flydsl_kernels_through_the_fhmoe_wrappers(monkeypatch):
    from aiter.moev2.migration import fhmoe, mxfp8
    from aiter.moev2.segments import flydsl_fhmoe
    from aiter.ops.flydsl.moe_common import GateMode

    _patch_lookup(monkeypatch, lambda p: None)
    p = _mxfp8_problem(gate_mode=GateMode.INTERLEAVE, gate_up_interleave=True)
    plain = resolver.resolve(p, mxfp8.SEGMENTS)
    res = resolver.resolve(api.fhmoe_problem(p), fhmoe.SEGMENTS)
    assert res.plan.structure()[0] == (
        "sort",
        "quant.a1",
        "flydsl_fhmoe.gemm1",
        "quant.inter",
        "flydsl_fhmoe.gemm2",
    )
    assert res.metadata.block_m == plain.metadata.block_m
    assert res.logs == plain.logs
    for stage, wrapper in (
        ("stage1", flydsl_fhmoe._flydsl_fhmoe_stage1_wrapper),
        ("stage2", flydsl_fhmoe._flydsl_fhmoe_stage2_wrapper),
    ):
        got, want = getattr(res.metadata, stage), getattr(plain.metadata, stage)
        assert got.func is wrapper
        assert (got.args, got.keywords) == (want.args, want.keywords)
    c = {
        "shared_w1": "w1",
        "shared_w1_scale": "s1",
        "shared_w2": "w2",
        "shared_w2_scale": "s2",
        "shared_expert_id": 255,
        "swiglu_limit": 7.0,
        "clamp_shared": False,
    }
    stage1, stage2 = (
        res.plan.starting(op).segment for op in (ops.Op.GEMM1, ops.Op.GEMM2)
    )
    assert stage1.call_args(c) == {
        "shared_w1": "w1",
        "shared_w1_scale": "s1",
        "shared_expert_id": 255,
        "swiglu_limit": 7.0,
        "clamp_shared": False,
    }
    assert stage2.call_args(c) == {
        "shared_w2": "w2",
        "shared_w2_scale": "s2",
        "shared_expert_id": 255,
    }
    # Separated gate/up without the w1 tag: legacy raises, v2 declines.
    res = resolver.resolve(api.fhmoe_problem(_mxfp8_problem()), fhmoe.SEGMENTS)
    assert res.plan is None


def test_fhmoe_capability_checks_match_legacy_on_the_shipped_table(monkeypatch):
    import aiter.fhmoe as legacy_fhmoe
    from aiter.moev2.migration import fhmoe
    from aiter.ops.flydsl.moe_common import GateMode

    monkeypatch.delenv("AITER_BYPASS_TUNE_CONFIG", raising=False)
    hy4 = {
        "model_dim": 6144,
        "inter_dim": 256,
        "experts": 257,
        "topk": 9,
        "dtype": torch.bfloat16,
        "hidden_pad": 0,
        "intermediate_pad": 0,
        "gate_mode": GateMode.INTERLEAVE,
        "doweight_stage1": False,
    }
    for m in (1, 7, 64, 1000, 8192, 70000):
        assert fhmoe.supports_dsv4_i384_fhmoe(m) == (
            legacy_fhmoe.supports_dsv4_i384_fhmoe(m)
        ), m
        assert fhmoe.supports_mxfp8_fhmoe_config(m, **hy4) == (
            legacy_fhmoe.supports_mxfp8_fhmoe_config(m, **hy4)
        ), m
    assert fhmoe.supports_dsv4_i384_fhmoe(64)
    assert fhmoe.supports_mxfp8_fhmoe_config(64, **hy4)
    with pytest.raises(ValueError, match="partially matches"):
        fhmoe._resolve_mxfp8_fhmoe_config_file(64, **{**hy4, "hidden_pad": 64})
    monkeypatch.setenv("AITER_BYPASS_TUNE_CONFIG", "1")
    assert not fhmoe.supports_dsv4_i384_fhmoe(64)


def test_fhmoe_lookups_need_stage_tiles_equal_to_block_m():
    from aiter.moev2.migration import a4w4, fhmoe

    def resolution(block_m, plan=()):
        stage1 = functools.partial(
            print, kernelName="flydsl_moe1_afp4_wfp4_bf16_t32x128x256_w2"
        )
        stage2 = functools.partial(
            print, kernelName="flydsl_moe2_afp4_wfp4_bf16_t32x128x128_atomic"
        )
        metadata = types.SimpleNamespace(block_m=block_m, stage1=stage1, stage2=stage2)
        return types.SimpleNamespace(metadata=metadata, plan=plan)

    fhmoe.LOCAL._check_fhmoe(resolution(32))
    with pytest.raises(NotImplementedError, match="block_m must match stage1 tile_m"):
        fhmoe.LOCAL._check_fhmoe(resolution(64))
    fhmoe.LOCAL._check_fhmoe(resolution(64, plan=None))
    a4w4.LOCAL._check_fhmoe(resolution(64))


_FLAT_ROW = {
    "block_m": 16,
    "ksplit": 0,
    "run_1stage": 1,
    "flat": 1,
    "xbf16": 1,
    "kernelName1": "_ZN5aiter49fmoe_bf16_pertokenMXfp4_g1u1_flat_novs_silu_16x32E",
    "kernelName2": "",
}


@pytest.mark.parametrize(
    "row,shape,bypass,outcome",
    [
        # MXMOE rows: legacy discards one whose block_m is not its kernels', else runs
        # it and raises.
        ({**_MXMOE_ROW, "block_m": 32}, (4096, 256, 288, 8), "0", "claimed"),
        (_MXMOE_ROW, (4096, 256, 288, 8), "0", "raises"),
        (_MXMOE_ROW, (4096, 256, 288, 8), "1", "claimed"),
        (_FLAT_ROW, (2560, 160, 512, 10), "0", "raises"),
        (_FLAT_ROW, (2560, 160, 512, 10), "1", "claimed"),
    ],
)
def test_fhmoe_checks_main_table_rows_of_kernels_it_does_not_run(
    monkeypatch, row, shape, bypass, outcome
):
    """A main-table row of kernels no FHMoE stage runs: where legacy discards it, or
    ignores it under AITER_BYPASS_TUNE_CONFIG, path fhmoe runs the FlyDSL heuristic as
    legacy does (the plan and the log lines); where legacy keeps it, it raises on that
    row's plan and the path declines."""
    from moe_dispatch import arch_sim, keys
    from moe_dispatch.differential import captured_logs, compare_fhmoe, legacy_fhmoe

    from aiter.moev2.migration import fhmoe

    monkeypatch.setenv("AITER_BYPASS_TUNE_CONFIG", bypass)
    with arch_sim.simulated_arch("gfx950"):
        p = _a4w4_problem(token=1, shape=shape, is_shuffled=True)
        _both_read(monkeypatch, ({tuned.exact_key(p): row}, {}))
        legacy.get_2stage_cfgs.cache_clear()
        args, kw = p.legacy_key()
        key = keys.Key("tuned", "base", args, tuple(sorted(kw.items())))
        with captured_logs():
            legacy_fhmoe(key)  # legacy logs its first read of the tables
            assert compare_fhmoe(fhmoe.PATH, key) == (outcome, None)
        res = resolver.resolve(api.fhmoe_problem(p), fhmoe.SEGMENTS)
    if outcome == "claimed":
        assert res.plan.structure()[0][2] == "flydsl_fhmoe.gemm1"
        discards = [text for _, text in res.logs if "discarding" in text]
        assert bool(discards) == (bypass == "0"), discards
    else:
        assert res.plan is None and res.declined.startswith("no segment")


def test_fhmoe_declines_where_legacy_raises_on_a_bypassed_opus_row(monkeypatch):
    from aiter.moev2.segments import flydsl_fhmoe
    from aiter.ops.flydsl.moe_common import GateMode

    row = {
        "block_m": 128,
        "ksplit": 0,
        "run_1stage": 0,
        "kernelName1": "opus_moe1_afp8_wfp4_bf16_t128x128x256",
        "kernelName2": "opus_moe2_a8w4_bf16_t32x128x256",
    }
    p = api.fhmoe_problem(
        _a8w4_problem(token=2048, gate_mode=GateMode.INTERLEAVE, is_shuffled=True)
    )
    checked = []

    def declines_row(problem, cells):
        checked.append(cells)
        return "legacy raises for the bypassed Opus row: requires sort block_m=32"

    monkeypatch.setattr(flydsl_fhmoe, "_legacy_row_rejection", lambda *a: None)
    monkeypatch.setattr(flydsl_fhmoe._OPUS_GEMM2, "check_row", lambda *a: None)
    monkeypatch.setattr(flydsl_fhmoe._OPUS_GEMM2, "declines_row", declines_row)
    assert flydsl_fhmoe.unowned_row_check(p, row).startswith("legacy raises")
    assert checked == [row]
    # Not an Opus stage 2: kept, nothing to parse.
    assert flydsl_fhmoe.unowned_row_check(p, {**row, "kernelName2": ""}) is None
    assert checked == [row]


def test_fhmoe_refuses_the_keys_fhmoe_never_dispatches():
    """The legacy reference of the `fhmoe` entry raises where `fhmoe_` raises before
    its dispatch, and path fhmoe takes none of those keys."""
    from moe_dispatch import arch_sim, keys
    from moe_dispatch.differential import fhmoe_refusal

    from aiter.moev2.migration import fhmoe
    from aiter.ops.flydsl.moe_common import GateMode

    def key(arch="gfx950", **kwargs):
        with arch_sim.simulated_arch(arch):
            args, kw = _a4w4_problem(is_shuffled=True, **kwargs).legacy_key()
            refusal = fhmoe_refusal(keys.Key("grid", "base", args, tuple(kw.items())))
            return refusal, fhmoe.takes(api.problem_from_key(args, kw, fhmoe=True))

    assert key() == (None, True)
    for kwargs, refusal in (
        ({"arch": "gfx942"}, "an arch other than gfx950"),
        ({"activation": ActivationType.Swiglu}, "an activation other than SiLU"),
        ({"is_ep": True}, "an expert mask"),
        ({"has_stage2_bias": True}, "expert biases"),
        ({"has_stage2_scatter": True}, "a stage 2 scatter"),
        ({"_exclude_mxmoe": True}, "a lookup without MXMOE rows"),
        (
            {"gate_mode": GateMode.INTERLEAVE},
            "activations of another format than the gate layout's",
        ),
    ):
        assert key(**kwargs) == (refusal, False), kwargs


def test_a8w4_and_mxfp8_run_the_dedicated_table_without_the_shared_expert():
    """`get_2stage_cfgs(config_file=...)` without the shared expert: the a8w4 and
    mxfp8 paths take every key of the shipped dedicated table, and run its exact rows
    (or decline where legacy raises without one) as legacy does."""
    from moe_dispatch import arch_sim, keys
    from moe_dispatch.differential import as_v2_record, forget_untuned_reports

    from aiter.moev2.migration import a8w4, mxfp8

    owners = {dtypes.fp4x2: a8w4, dtypes.fp8: mxfp8}
    checked = collections.Counter()
    with arch_sim.simulated_arch("gfx950") as (gfx, cu_num):
        for key in keys.fhmoe_keys(gfx, cu_num, dtypes.fp8):
            args, kwargs = key.args, key.call_kwargs()
            path = owners[args[7]]
            p = api.problem_from_key(args, kwargs)
            assert path.takes(p) and p.shared is None, key.label()
            forget_untuned_reports()
            want, want_logs = _outcome(
                legacy.get_2stage_cfgs.__wrapped__, *args, **kwargs
            )
            out, logs = _outcome(path.LOCAL.dispatch_record, args, kwargs)
            if "error" in want:
                assert out is None and logs == [], key.label()
            else:
                assert (out, logs) == (as_v2_record(want), want_logs), key.label()
            checked[path.NAME, "error" in want] += 1
    assert {name for name, _ in checked} == {"a8w4", "mxfp8"}
    assert checked["a8w4", False] and checked["mxfp8", False]


def test_fhmoe_call_raises_the_legacy_api_errors():
    import re

    tensor = torch.empty(0)
    weight = torch.empty(0, dtype=dtypes.fp8)
    call = {
        "hidden_states": tensor,
        "w1": weight,
        "w2": weight,
        "topk_weight": tensor,
        "topk_ids": tensor,
        "shared_w1": weight,
        "shared_w2": weight,
        "shared_w1_scale": tensor,
        "shared_w2_scale": tensor,
        "shared_expert_id": 0,
    }
    for change in (
        {},
        {"quant_type_a": QuantType.per_1x32},
        {"quant_dtype_a": dtypes.bf16},
        {"quant_dtype_a2": dtypes.fp8},
        {"a1_scale": tensor, "a2_scale": tensor},
        {"w1_global_scale": tensor},
        {"post_gemm2_rms_weight": tensor, "a1_scale": tensor},
        {"herd_topk": 1},
        {"herd_topk": 1, "w1_global_scale": tensor},
        {"deterministic": True},
    ):
        with pytest.raises(Exception) as legacy_error:
            legacy.fused_moe(**call, **change)
        with pytest.raises(
            type(legacy_error.value), match=re.escape(str(legacy_error.value))
        ):
            api.fused_moe(**call, **change)


def _fhmoe_claims_call(monkeypatch):
    from aiter.moev2.migration import fhmoe
    from aiter.moev2.segments import grouped_gfx1250
    from aiter.ops.flydsl.moe_common import GateMode

    monkeypatch.setattr(fhmoe, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(grouped_gfx1250, "get_gfx_runtime", lambda: "gfx950")
    for name in (
        "AITER_USE_GROUPED_GEMM",
        "GPU_ARCHS",
        "TARGET_ARCH",
        "AITER_GPU_ARCHS",
        "AITER_FORCE_GFX1250",
        "AITER_ONLINE_TUNE",
    ):
        monkeypatch.delenv(name, raising=False)
    return {
        "hidden_states": torch.empty(1, dtype=torch.bfloat16),
        "w1": torch.empty(1, dtype=dtypes.fp4x2),
        "gate_mode": GateMode.INTERLEAVE.value,
        "w1_scale": torch.empty(1),
        "w2_scale": torch.empty(1),
        "expert_mask": None,
        "doweight_stage1": False,
        "a1_scale": None,
        "a2_scale": None,
        "num_local_tokens": None,
    }


def test_fhmoe_leaves_legacy_grouped_gfx1250_calls_to_legacy(monkeypatch):
    from aiter.moev2.migration import fhmoe
    from aiter.ops.flydsl.moe_common import GateMode

    call = _fhmoe_claims_call(monkeypatch)
    assert fhmoe.claims(call)
    monkeypatch.setenv("AITER_USE_GROUPED_GEMM", "1")
    monkeypatch.setenv("GPU_ARCHS", "gfx950;gfx1250")
    call_cache.clear()
    assert not fhmoe.claims(call)
    assert fhmoe.why_not(call) == (
        "interleaved gate/up on legacy's grouped gfx1250 path"
    )
    # The grouped branch runs fp8 activations into MXFP4 weights only.
    assert fhmoe.claims({**call, "w1": torch.empty(1, dtype=dtypes.fp8)})
    assert fhmoe.claims({**call, "gate_mode": GateMode.SEPARATED.value})


def test_fhmoe_dispatches_a_full_fhmoe_call(monkeypatch):
    """Every `fhmoe_` argument plus the `fused_moe_` defaults `run` adds reach the
    dispatch key; calls with arguments no FHMoE stage takes are refused up front."""
    from aiter.fhmoe import fhmoe_
    from aiter.moev2.execute import executor
    from aiter.moev2.migration import fhmoe
    from aiter.moev2.policy import quant_remap
    from aiter.moev2.shapes import get_padded_M
    from aiter.ops.flydsl.moe_common import GateMode

    _patch_lookup(monkeypatch, lambda p: None)
    experts, model_dim, inter_dim, topk, token = 9, 256, 128, 3, 4
    params = inspect.signature(fhmoe_).parameters
    call = {
        name: param.default
        for name, param in params.items()
        if param.default is not inspect.Parameter.empty
    }
    w1 = torch.empty(experts, 2 * inter_dim, model_dim // 2, dtype=dtypes.fp4x2)
    w2 = torch.empty(experts, model_dim, inter_dim // 2, dtype=dtypes.fp4x2)
    for w in (w1, w2):
        w.is_shuffled = True
    call.update(
        hidden_states=torch.empty(token, model_dim, dtype=torch.bfloat16),
        w1=w1,
        w2=w2,
        topk_weight=torch.empty(token, topk),
        topk_ids=torch.zeros(token, topk, dtype=torch.int32),
        w1_scale=torch.empty(1),
        w2_scale=torch.empty(1),
        activation=ActivationType.Silu.value,
        quant_type=QuantType.per_1x32.value,
        gate_mode=GateMode.INTERLEAVE.value,
        shared_expert_id=experts - 1,
    )
    assert set(call) == set(params)
    c = executor.prologue({**call, **fhmoe._OP_DEFAULTS}, quant_remap, prepare=False)
    args, kwargs, _ = api.dispatch_key(c, dtypes.fp8, None)
    resolution, _ = fhmoe.LOCAL.dispatch(
        args, tuple(kwargs.items()), "gfx950", 256, get_padded_M(token), emit=False
    )
    assert resolution.plan.structure()[0] == (
        "sort",
        "quant.a1",
        "flydsl_fhmoe.gemm1",
        "quant.inter",
        "flydsl_fhmoe.gemm2",
    )
    monkeypatch.setattr(fhmoe, "get_gfx_runtime", lambda: "gfx950")
    assert fhmoe.why_not(call) is None
    scale = torch.empty(1)
    assert fhmoe.why_not({**call, "num_local_tokens": scale}) is None
    assert fhmoe.why_not({**call, "doweight_stage1": True}) == "doweight_stage1"
    # Activations quantized to the gate layout's format with their a1_scale run; the
    # scales no kernel reads are refused, as on the per_1x32 paths.
    fp8_hidden = torch.empty(token, model_dim, dtype=dtypes.fp8)
    fp4_hidden = torch.empty(token, model_dim // 2, dtype=dtypes.fp4x2)
    separated = {"gate_mode": GateMode.SEPARATED.value}
    for change in (
        {"hidden_states": fp8_hidden, "a1_scale": scale},
        {"hidden_states": fp4_hidden, "a1_scale": scale, **separated},
    ):
        assert fhmoe.why_not({**call, **change}) is None, change
    for change, why in (
        ({"a2_scale": scale}, "a2_scale"),
        ({"a1_scale": scale}, "a1_scale with torch.bfloat16 activations into"),
        ({"hidden_states": fp8_hidden, "a1_scale": scale, **separated}, "a1_scale"),
        ({"hidden_states": fp8_hidden}, "fp8 hidden_states without a1_scale"),
    ):
        assert fhmoe.why_not({**call, **change}).startswith(why), change


def test_fhmoe_leaves_calls_with_a_registered_presort_to_legacy(monkeypatch):
    from aiter.moev2.migration import fhmoe

    call = _fhmoe_claims_call(monkeypatch)
    assert fhmoe.claims(call)
    register_presorted_moe({"M": 2})
    try:
        assert fhmoe.why_not(call) == "a registered presort"
    finally:
        register_presorted_moe(None)
    assert fhmoe.claims(call)
    monkeypatch.setenv("AITER_ONLINE_TUNE", "1")
    assert fhmoe.why_not(call) is None
    monkeypatch.delenv("AITER_ONLINE_TUNE")
    monkeypatch.setattr(fhmoe, "get_gfx_runtime", lambda: "gfx942")
    assert fhmoe.why_not(call) == "arch gfx942"


def test_a_whole_graph_request_carries_the_output_buffer_like_legacy(monkeypatch):
    from aiter import fused_moe_registry
    from aiter.moev2.migration import a8w8_pt, local

    seen = []

    def implementation(request, config):
        seen.append(request.output)
        return torch.zeros(2, 64, dtype=dtypes.bf16)

    monkeypatch.setitem(fused_moe_registry._IMPLEMENTATIONS, "fake", implementation)
    monkeypatch.setattr(local, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(local, "get_cu_num", lambda: 256)
    row = {"kernelName1": "impl__fake__cfg", "kernelName2": "", "block_m": 32}
    _patch_lookup(monkeypatch, lambda problem: row)
    call = _per_tensor_op_call()
    call["output"] = torch.empty(2, 64, dtype=dtypes.bf16)
    assert a8w8_pt.PATH.run(call) is call["output"]
    assert len(seen) == 1 and seen[0] is call["output"]


def test_the_gfx942_whole_graph_request_carries_the_swiglu_clamp(monkeypatch):
    """The clamp the default FlyDSL whole graph is chosen for reaches its request as
    the caller's value: 3.0, and inf for no clamp (the kernels key their compiles on
    it)."""
    from moe_dispatch import arch_sim

    from aiter import fused_moe_registry
    from aiter.moev2.migration import a8w8_pt, local

    seen = []

    def implementation(request, config):
        seen.append(request.swiglu_limit)
        return torch.zeros(2, 256, dtype=dtypes.bf16)

    monkeypatch.setitem(
        fused_moe_registry._IMPLEMENTATIONS, "flydsl_gfx942", implementation
    )
    _patch_lookup(monkeypatch, lambda problem: None)
    with arch_sim.simulated_arch("gfx942") as (gfx, cu_num):
        monkeypatch.setattr(local, "get_gfx_runtime", lambda: gfx)
        monkeypatch.setattr(local, "get_cu_num", lambda: cu_num)
        for limit in (3.0, math.inf):
            call = _per_tensor_op_call()
            call.update(
                hidden_states=torch.empty(2, 256, dtype=dtypes.bf16),
                w1=torch.empty(4, 256, 256, dtype=dtypes.fp8),
                w2=torch.empty(4, 256, 128, dtype=dtypes.fp8),
                activation=ActivationType.Swiglu.value,
                swiglu_limit=limit,
            )
            call["w1"].is_shuffled = call["w2"].is_shuffled = True
            a8w8_pt.PATH.run(call)
    assert seen == [3.0, math.inf]


def test_the_default_whole_graph_runs_fnuz_fp8_activations_only():
    """The gfx942 backend quantizes activations to fnuz FP8 only: a per-token SiLU
    clamp with other activations gets no default whole graph."""
    from moe_dispatch import arch_sim

    from aiter.moev2.segments.whole_graph import WholeGraph, flydsl_clamps_by_default

    with arch_sim.simulated_arch("gfx942") as (gfx, cu_num):
        for q_dtype_a, runs in ((dtypes.fp8, True), (dtypes.bf16, False)):
            args = (64, 4096, 192, 64, 8, dtypes.bf16, q_dtype_a, dtypes.fp8)
            args += (QuantType.per_Token, True, ActivationType.Silu, False, 0, 0)
            p = MoeProblem.from_legacy_key(
                *args, is_shuffled=True, swiglu_limit=3.0, arch=gfx, cu_num=cu_num
            )
            assert flydsl_clamps_by_default(p)
            assert (WholeGraph().default_params(p) is not None) is runs, q_dtype_a


def test_shape_helpers_moved_verbatim():
    from aiter.moev2 import shapes
    from aiter.moev2.segments import ck

    assert legacy.get_padded_M is shapes.get_padded_M
    assert legacy.get_inter_dim is shapes.get_inter_dim
    assert legacy._is_row_major_2d is shapes._is_row_major_2d
    assert legacy._require_shuffled_gfx950_fp8 is ck._require_shuffled_gfx950_fp8
    assert shapes.get_inter_dim((4, 32, 64), (4, 64, 16)) == (4, 64, 16)


def test_shape_is_frozen():
    s = Shape(1, 2, 3, 4, 5)
    with pytest.raises(AttributeError):
        s.m = 3
    assert ActSpec("silu").activation == ActivationType.Silu
    assert WeightLayout("16x16", "separated").g1u1


# 5.1 tuning candidates


def test_param_space_matches_the_legacy_tuner_for_every_key():
    _subprocess_check("param_space_checks.py")


def _tuning_problem(
    activation=ActivationType.Silu,
    quant=QuantType.per_Token,
    g1u1=True,
    dtype=dtypes.bf16,
    **kw,
):
    fp8 = dtypes.fp8
    args = (64, 7168, 256, 256, 8, dtype, fp8, fp8, quant, g1u1, activation)
    args += (kw.pop("doweight", False), 0, 0)
    return MoeProblem.from_legacy_key(*args, **kw, arch="gfx950", cu_num=256)


def test_segments_list_no_candidates_by_default():
    assert Segment().param_space(_tuning_problem()) == ()


def test_ck_param_space_lists_the_codegen_instances():
    from aiter.moev2.segments import ck
    from aiter.moev2.segments.defaults import TUNE_BLOCK_MS

    for segment, stage in ((ck.CkGemm1(), 1), (ck.CkGemm2(), 2)):
        space = segment.param_space(_tuning_problem())
        assert space
        for params in space:
            assert params["kernel"].startswith(f"moe_ck2stages_gemm{stage}_")
            assert params["block_m"] in TUNE_BLOCK_MS and params["nt"] is False
        blockscale = segment.param_space(_tuning_problem(quant=QuantType.per_1x128))
        plain = [p for p in blockscale if "Splitk" not in p["kernel"]]
        kernels = collections.Counter(p["kernel"] for p in plain)
        assert kernels and set(kernels.values()) == {2}
        assert {p["nt"] for p in blockscale} == {False, True}
        assert {p.get("ksplit") for p in plain} == ({0} if stage == 1 else {None})
        assert {p.get("ksplit") for p in space} == {None}


def test_ck_param_space_lists_the_1x128_split_k_codegen_list(monkeypatch):
    from aiter.moev2.dispatch import coverage
    from aiter.moev2.migration import a8w8_blockscale as path
    from aiter.moev2.segments import ck

    def split_k(problem, suffix="_B16"):
        act, doweight = problem.activation.kind, "doweight_stage1" in problem.features
        space = ck.CkGemm1().param_space(problem)
        assert all(f"_{act}_" in p["kernel"] for p in space)
        assert all(f"MulRoutedWeight{int(doweight)}" in p["kernel"] for p in space)
        assert all(("Splitk" in p["kernel"]) == bool(p.get("ksplit")) for p in space)
        out = collections.defaultdict(set)
        for p in space:
            if p.get("ksplit"):
                assert p["kernel"].endswith(suffix), p["kernel"]
                parts = p["kernel"].split("_")
                out[parts[3], parts[6]].add((p["ksplit"], p["block_m"], p["nt"]))
        return out

    blockscale = functools.partial(_tuning_problem, quant=QuantType.per_1x128)
    space = split_k(blockscale())
    # 7168: split-K 2, 4, 7 and 8 leave multiples of 128.
    every = {(k, nt) for k in (2, 4, 7, 8) for nt in (False, True)}
    assert space == {
        ("128x16x128x128", "v1"): {(k, 16, nt) for k, nt in every},
        ("256x16x128x256", "v1"): {(k, 16, nt) for k, nt in every},
        ("256x32x128x128", "v1"): {(k, 32, nt) for k, nt in every},
        ("256x64x128x128", "v1"): {(k, 64, nt) for k, nt in every},
        ("256x64x128x128", "v3"): {(k, 64, nt) for k, nt in every},
    }
    assert split_k(blockscale(dtype=dtypes.fp16), "_F16") == space
    assert split_k(blockscale(ActivationType.Gelu)) == space
    assert split_k(blockscale(doweight=True)) == space
    # The split-K post-activation does Silu and Gelu only, without the clamp.
    assert not split_k(blockscale(ActivationType.GeluTanh))
    assert not split_k(blockscale(swiglu_limit=7.0))
    # 0 and inf are no clamp, as in legacy.
    assert split_k(blockscale(swiglu_limit=0.0)) == space
    assert split_k(blockscale(swiglu_limit=math.inf)) == space
    assert not split_k(_tuning_problem())
    assert not any(
        "Splitk" in p["kernel"] for p in ck.CkGemm2().param_space(blockscale())
    )

    # A shipped row (qwen3_235b, 2 tokens): its kernel, `block_m` and split-K.
    fp8 = dtypes.fp8
    args = (2, 4096, 384, 128, 8, dtypes.bf16, fp8, fp8, QuantType.per_1x128, True)
    p = MoeProblem.from_legacy_key(
        *args, ActivationType.Silu, False, 0, 0, arch="gfx950", cu_num=256
    )
    stage1 = (
        "moe_ck2stages_gemm1_256x32x128x128_1x4_MulABScaleExpertWeightA8W8blkscale"
        "Splitk_v1_Nswizzle0_Quant4_MulRoutedWeight0_silu_F8_F8_B16"
    )
    stage2 = (
        "moe_ck2stages_gemm2_256x32x128x128_1x4_MulABScaleExpertWeightA8W8blkscale"
        "_v1_Nswizzle0_Quant4_MulRoutedWeight1_F8_F8_B16"
    )
    assert Params(kernel=stage1, block_m=32, nt=False, ksplit=4) in (
        ck.CkGemm1().param_space(p)
    )
    at_3072 = dataclasses.replace(p, shape=dataclasses.replace(p.shape, model_dim=3072))
    ksplits = {k for k, _, _ in split_k(at_3072)[("256x32x128x128", "v1")]}
    assert ksplits == {2, 3, 4, 6, 8}
    plain = stage1.replace("Splitk", "")
    assert Params(kernel=plain, block_m=32, nt=False, ksplit=0) in (
        ck.CkGemm1().param_space(p)
    )
    for kernel, ksplit in ((stage1, 4), (plain, 0)):
        row = {"block_m": 32, "ksplit": ksplit, "run_1stage": 0, "nt": 0}
        row |= {"kernelName1": kernel, "kernelName2": stage2}
        _patch_lookup(monkeypatch, lambda _, row=row: row)
        res = resolver.resolve(p, path.SEGMENTS)
        assert res.plan.source == "tuned", res.declined
        assert res.metadata.ksplit == ksplit
        keywords = res.metadata.stage1.keywords
        assert (keywords["kernelName"], keywords["splitk"]) == (kernel, ksplit)
        reasons = coverage.param_reasons(p, res.plan)
        assert [s.name for s, _ in reasons] == ["ck.gemm1", "ck.gemm2"]
        assert all(reason is None for _, reason in reasons), reasons


def test_ck_param_space_lists_the_activations_the_codegen_builds():
    from aiter.moev2.segments import ck

    for activation in (ActivationType.Swiglu, ActivationType.GeluTanh):
        space = ck.CkGemm1().param_space(_tuning_problem(activation))
        assert space, activation
        assert all(f"_{activation.name.lower()}_" in p["kernel"] for p in space)
    # Legacy's CK codegen maps no SiTUv2 (`ACT_OP_MAP`): its tuner raises there.
    assert ck.CkGemm1().param_space(_tuning_problem(ActivationType.Situv2)) == ()


def test_param_space_lists_no_1x128_swiglu_ck_module_kernel():
    from aiter.moev2.segments import asm, ck

    segments = (ck.CkGemm1(), ck.CkGemm2(), asm.AsmStage1Blockscale())
    blockscale = functools.partial(_tuning_problem, quant=QuantType.per_1x128)
    for segment in segments:
        assert segment.param_space(blockscale(ActivationType.GeluTanh)), segment.name
        assert segment.param_space(blockscale(ActivationType.Swiglu)) == ()
    # Only 1x128: the per-token Swiglu module builds.
    assert ck.CkGemm2().param_space(_tuning_problem(ActivationType.Swiglu))


def test_asm_stage1_param_space_reads_the_arch_kernel_table(monkeypatch, tmp_path):
    import aiter.jit.core
    from aiter.moev2.segments import asm

    space = asm.AsmStage1().param_space(_tuning_problem())
    assert space and all("pertokenFp8_g1u1" in p["kernel"] for p in space)
    doweight = asm.AsmStage1().param_space(_tuning_problem(doweight=True))
    assert doweight and all("_doweight_" in p["kernel"] for p in doweight)
    blockscale = asm.AsmStage1Blockscale().param_space(
        _tuning_problem(quant=QuantType.per_1x128)
    )
    assert blockscale and all("_blockscale_" in p["kernel"] for p in blockscale)
    assert asm.AsmStage1().param_space(_tuning_problem(quant=QuantType.per_1x128)) == ()
    monkeypatch.setattr(aiter.jit.core, "AITER_ASM_DIR", str(tmp_path))
    assert asm.AsmStage1().param_space(_tuning_problem()) == ()


def test_tuning_candidates_skip_problems_legacy_does_not_tune():
    from aiter.moev2.segments import asm, ck

    g1u0 = _tuning_problem(quant=QuantType.per_1x128, g1u1=False)
    assert asm.AsmStage1Blockscale().accepts(g1u0) and ck.CkGemm2().accepts(g1u0)
    assert asm.AsmStage1Blockscale().param_space(g1u0) == ()
    assert ck.CkGemm2().param_space(g1u0) == ()
    fp4 = dtypes.fp4x2
    args = (64, 7168, 256, 256, 8, dtypes.bf16, fp4, fp4, QuantType.per_1x32, True)
    args += (ActivationType.Swiglu, False, 0, 0)
    a4w4_swiglu = MoeProblem.from_legacy_key(*args, arch="gfx950", cu_num=256)
    assert ck.CkGemm1().accepts(a4w4_swiglu)
    assert ck.CkGemm1().param_space(a4w4_swiglu) == ()


def _mx_problem(
    q_a,
    q_w,
    activation=ActivationType.Silu,
    arch="gfx950",
    out=None,
    inter_dim=256,
    doweight=False,
    **kwargs,
):
    out = out or dtypes.bf16
    args = (64, 7168, inter_dim, 256, 8, out, q_a, q_w, QuantType.per_1x32, True)
    args += (activation, doweight, 0, 0)
    return MoeProblem.from_legacy_key(*args, **kwargs, arch=arch, cu_num=256)


def test_flydsl_param_space_splits_the_legacy_candidates_by_segment():
    from aiter.moev2.segments import flydsl_fhmoe, mxfp4

    a4w4 = _mx_problem(dtypes.fp4x2, dtypes.fp4x2)
    gemm1 = mxfp4.FlydslGemm1().param_space(a4w4)
    fused = mxfp4.FlydslGemm1Quant().param_space(a4w4)
    layout1 = mxfp4.FlydslGemm1Layout().param_space(a4w4)
    assert gemm1 and fused and layout1
    assert not any(p["kernel"].endswith("_fp4") for p in gemm1)
    assert all(p["kernel"].endswith("_fp4") for p in fused + layout1)
    assert {p["block_m"] for p in layout1} == {32, 64, 128}
    gemm2 = mxfp4.FlydslGemm2().param_space(a4w4)
    assert gemm2 and all(p["kernel"].startswith("flydsl_moe2_a") for p in gemm2)
    layout2 = mxfp4.FlydslLayoutGemm2().param_space(a4w4)
    scatter = mxfp4.FlydslLayoutGemm2Scatter().param_space(a4w4)
    assert layout2 and scatter
    assert all("_scatter" in p["kernel"] for p in scatter)
    assert not any("_scatter" in p["kernel"] for p in layout2)
    for fhmoe in (
        flydsl_fhmoe.FlydslFhmoeGemm1(),
        flydsl_fhmoe.FlydslFhmoeGemm1Quant(),
        flydsl_fhmoe.FlydslFhmoeGemm2(),
    ):
        assert fhmoe.param_space(a4w4) == ()

    a16wi4 = _mx_problem(dtypes.bf16, dtypes.i4x2)
    gemm2 = [p["kernel"] for p in mxfp4.FlydslGemm2().param_space(a16wi4)]
    assert any("_atomic" in n for n in gemm2) and any("_reduce" in n for n in gemm2)
    assert not any("_persist" in n for n in gemm2)
    assert mxfp4.FlydslGemm1Layout().param_space(a16wi4) == ()

    # a16w4's stage 2 always scatters atomically: its reduce and persist names are
    # the same kernel, so only the atomic one is listed.
    a16w4 = _mx_problem(dtypes.bf16, dtypes.fp4x2, ActivationType.Situv2)
    gemm2 = [p["kernel"] for p in mxfp4.FlydslGemm2().param_space(a16w4)]
    assert gemm2 and not any("_reduce" in n or "_persist" in n for n in gemm2)


def test_gfx942_a8w4_param_space_is_the_legacy_tuners():
    """Legacy tunes gfx942 a8w4 over FlyDSL alone: the `_g942` stage 1 (the `_qi`
    names up to `A8W4_GFX942_QI_MAX_TOKEN` tokens) and the a16w4 stage 2 at its own
    block_m, its reduce and persist names too; each pair is a tuned plan."""
    from moe_dispatch import arch_sim

    from aiter.moev2.migration import a8w4
    from aiter.moev2.segments import asm, mxfp4
    from aiter.moev2.tuning.candidates import Filters
    from aiter.ops.flydsl.moe_kernels import A8W4_GFX942_QI_MAX_TOKEN

    g942, qi = mxfp4.FlydslGemm1Gfx942(), mxfp4.FlydslGemm1Gfx942Raw()
    gemm2 = mxfp4.FlydslGemm2()
    with arch_sim.simulated_arch("gfx942") as (gfx, cu_num):
        for token in (A8W4_GFX942_QI_MAX_TOKEN, A8W4_GFX942_QI_MAX_TOKEN + 1):
            args = (token, 3584, 512, 896, 16, dtypes.bf16, dtypes.fp8, dtypes.fp4x2)
            args += (QuantType.per_1x32, True, ActivationType.Situv2, False, 0, 0)
            p = MoeProblem.from_legacy_key(
                *args, is_shuffled=True, arch=gfx, cu_num=cu_num
            )
            stage1 = g942.param_space(p)
            assert stage1 and all("_g942" in c["kernel"] for c in stage1)
            assert not any(c["kernel"].endswith("_qi") for c in stage1)
            raw = qi.param_space(p)
            assert all(c["kernel"].endswith("_qi") for c in raw)
            assert bool(raw) == (token <= A8W4_GFX942_QI_MAX_TOKEN), token
            stage2 = gemm2.param_space(p)
            names = [c["kernel"] for c in stage2]
            assert all(n.startswith("flydsl_moe2_abf16_wfp4_bf16_") for n in names)
            assert any("_reduce" in n for n in names)
            assert any("_persist" in n for n in names)
            assert asm.AsmFmoe1Stage().param_space(p) == ()
            assert mxfp4.FlydslGemm1().param_space(p) == ()
        first = stage1[0]
        second = next(c for c in stage2 if c["block_m"] == first["block_m"])
        structure = next(
            s
            for s in resolver.feasible_plans(p, a8w4.SEGMENTS)[0]
            if g942.name in {segment.name for segment in s}
        )
        res = resolver.build(p, structure, {g942.name: first, gemm2.name: second})
        assert res.plan is not None and res.plan.source == "tuned", res.declined
    only = Filters.from_env({"TUNE_ONLY": "flydsl"}).only
    assert {g942.name, qi.name, gemm2.name} <= only


def test_gfx942_a8w4_qi_stage1_reads_bf16_activations():
    """Legacy hands a `_qi` stage 1 the caller's activations as bf16."""
    from aiter.moev2.segments import mxfp4

    c = {"hidden_states": torch.empty(2, 64, dtype=dtypes.fp16)}
    assert mxfp4.FlydslGemm1Gfx942Raw().raw_input(c).dtype == dtypes.bf16
    assert mxfp4.FlydslGemm1Gfx942().raw_input(c) is c["hidden_states"]


def test_flydsl_param_space_lists_the_int4_atomic_and_reduce_stage2():
    from aiter.moev2.segments import mxfp4
    from aiter.ops.flydsl import moe_kernels

    for arch, out, token in (
        ("gfx950", dtypes.bf16, "bf16"),
        ("gfx942", dtypes.fp16, "f16"),
    ):
        a16wi4 = _mx_problem(dtypes.bf16, dtypes.i4x2, arch=arch, out=out)
        s2 = moe_kernels.get_flydsl_stage2_kernels_int4_bf16(token)
        space = mxfp4.FlydslGemm2().param_space(a16wi4)
        assert {(p["kernel"], p["block_m"]) for p in space} == {
            (name, k["tile_m"]) for name, k in s2.items()
        }
        assert {s2[p["kernel"]]["mode"] for p in space} == {"atomic", "reduce"}


def test_flydsl_param_space_follows_the_legacy_name_rules():
    from aiter.moev2.segments import mxfp4
    from aiter.ops.flydsl import moe_kernels

    a4w4 = _mx_problem(dtypes.fp4x2, dtypes.fp4x2)
    s1 = moe_kernels.get_flydsl_stage1_kernels("fp4", "fp4", "bf16")
    unfused = mxfp4.FlydslGemm1().param_space(a4w4)
    fused = {p["kernel"] for p in mxfp4.FlydslGemm1Quant().param_space(a4w4)}
    assert unfused and all(s1[p["kernel"]].get("k_batch", 1) == 1 for p in unfused)
    split_k = {n + "_fp4" for n, k in s1.items() if k.get("k_batch", 1) > 1}
    assert split_k & fused

    s2 = moe_kernels.get_flydsl_stage2_kernels("fp4", "fp4", "bf16")
    sbm = [p for p in mxfp4.FlydslGemm2().param_space(a4w4) if "_sbm" in p["kernel"]]
    assert sbm
    for p in sbm:
        name, block_m = p["kernel"].rsplit("_sbm", 1)
        assert int(block_m) == p["block_m"] == 2 * s2[name]["tile_m"]

    f16 = _mx_problem(dtypes.fp4x2, dtypes.fp4x2, out=dtypes.fp16)
    names = [p["kernel"] for p in mxfp4.FlydslGemm2().param_space(f16)]
    assert names and all("_wfp4_f16_" in n for n in names)


def test_flydsl_param_space_lists_none_where_dispatch_discards_the_row():
    from aiter.moev2.segments import mxfp4

    gelu = _mx_problem(dtypes.fp4x2, dtypes.fp4x2, ActivationType.Gelu)
    segments = (mxfp4.FlydslGemm1(), mxfp4.FlydslGemm2(), mxfp4.FlydslGemm1Layout())
    for segment in segments:
        assert segment.accepts(gelu)
        assert segment.param_space(gelu) == ()


def test_flydsl_param_space_lists_a16w4_and_a16wi4_on_gfx942(monkeypatch):
    from aiter.moev2.dispatch import coverage
    from aiter.moev2.migration import a16wi4 as path
    from aiter.moev2.segments import mxfp4

    segments = (mxfp4.FlydslGemm1(), mxfp4.FlydslGemm1Quant(), mxfp4.FlydslGemm2())

    def space(*args, **kwargs):
        p = _mx_problem(*args, **kwargs)
        assert any(s.accepts(p) for s in segments), p
        return [(s.name, c) for s in segments for c in s.param_space(p)]

    situv2 = ActivationType.Situv2
    for q_w in (dtypes.fp4x2, dtypes.i4x2):
        for out in (dtypes.bf16, dtypes.fp16):
            on_gfx942 = space(dtypes.bf16, q_w, situv2, "gfx942", out=out)
            assert on_gfx942 == space(dtypes.bf16, q_w, situv2, "gfx950", out=out)
            assert on_gfx942
    # No FlyDSL segment accepts these on gfx942; a later capability must not list them.
    for q_a, q_w in ((dtypes.fp4x2, dtypes.fp4x2), (dtypes.fp8, dtypes.fp4x2)):
        assert not mxfp4._gfx942_a16w(_mx_problem(q_a, q_w, situv2, "gfx942"))

    # A shipped gfx942 row (3584/3072 E112 top15, 16 tokens).
    args = (16, 3584, 3072, 112, 15, dtypes.bf16, dtypes.bf16, dtypes.i4x2)
    p = MoeProblem.from_legacy_key(
        *args, QuantType.per_1x32, True, situv2, False, 0, 0, arch="gfx942", cu_num=304
    )
    row = {"block_m": 16, "ksplit": 0, "run_1stage": 0, "nt": 0}
    row |= {
        "kernelName1": "flydsl_moe1_abf16_wint4_bf16_t16x64x128",
        "kernelName2": "flydsl_moe2_abf16_wint4_bf16_t16x128x256_reduce",
    }
    _patch_lookup(monkeypatch, lambda _: row)
    res = resolver.resolve(p, path.SEGMENTS)
    assert res.plan.source == "tuned", res.declined
    reasons = coverage.param_reasons(p, res.plan)
    assert [s.name for s, _ in reasons] == ["flydsl.gemm1", "flydsl.gemm2"]
    assert all(reason is None for _, reason in reasons), reasons


def test_flydsl_param_space_lists_bf16_candidates_where_legacy_tunes_them():
    from aiter.moev2.segments import mxfp4

    def bf16(arch="gfx950", activation=ActivationType.Silu, doweight=False):
        args = (64, 7168, 256, 256, 8, dtypes.bf16, dtypes.bf16, dtypes.bf16)
        args += (QuantType.No, True, activation, doweight, 0, 0)
        return MoeProblem.from_legacy_key(*args, arch=arch, cu_num=256)

    for arch in ("gfx942", "gfx950"):
        gemm1 = mxfp4.FlydslGemm1().param_space(bf16(arch))
        gemm2 = mxfp4.FlydslGemm2().param_space(bf16(arch))
        assert gemm1 and all("_abf16_wbf16_bf16_" in p["kernel"] for p in gemm1)
        assert gemm2 and all("_abf16_wbf16_bf16_" in p["kernel"] for p in gemm2)
    assert mxfp4.FlydslGemm1Quant().param_space(bf16()) == ()
    for declined in (
        bf16("gfx1201"),
        bf16(activation=ActivationType.Gelu),
        bf16(doweight=True),
    ):
        assert mxfp4.FlydslGemm1().param_space(declined) == ()


def _mxmoe_segments():
    from aiter.moev2.segments import mxfp4

    return (mxfp4.MxmoeGemm1(), mxfp4.MxmoeGemm1Raw(), mxfp4.MxmoeGemm2())


def test_doweight_on_the_token_major_flydsl_stages_and_opus_stage2():
    from aiter.moev2.segments import flydsl_fhmoe, mxfp4, opus

    takes = (
        mxfp4.FlydslGemm1(),
        mxfp4.FlydslGemm1Quant(),
        mxfp4.FlydslGemm2(),
        opus.OpusGemm2(),
    )
    leaves = (
        mxfp4.FlydslGemm1Layout(),
        mxfp4.FlydslLayoutGemm2(),
        mxfp4.FlydslLayoutGemm2Scatter(),
        *_mxmoe_segments(),
        opus.OpusGemm1(),
        opus.OpusGemm1Layout(),
        flydsl_fhmoe.FlydslFhmoeGemm1(),
        flydsl_fhmoe.FlydslFhmoeGemm1Quant(),
        flydsl_fhmoe.FlydslFhmoeGemm2(),
    )
    accepted = set()
    for q_a, q_w in (
        (dtypes.fp4x2, dtypes.fp4x2),
        (dtypes.fp8, dtypes.fp4x2),
        (dtypes.fp8, dtypes.fp8),
        (dtypes.bf16, dtypes.fp4x2),
        (dtypes.bf16, dtypes.i4x2),
    ):
        act = ActivationType.Situv2 if q_a == dtypes.bf16 else ActivationType.Silu
        plain = _mx_problem(q_a, q_w, act)
        doweight = _mx_problem(q_a, q_w, act, doweight=True)
        for segment in takes + leaves:
            if not segment.accepts(plain):
                continue
            accepted.add(segment.name)
            key = (segment.name, q_a, q_w)
            # The a16w-mix stages (bf16 activations) never apply the routing weights
            # (todo 5.70).
            applies = segment in takes and q_a != dtypes.bf16
            assert segment.accepts(doweight) == applies, key
            space = segment.param_space(doweight)
            assert space == (segment.param_space(plain) if applies else ())
            assert space or not applies, key
    assert accepted == {s.name for s in takes + leaves}


def test_doweight_resolves_tuned_flydsl_and_opus_rows(monkeypatch):
    from aiter.moev2.dispatch import coverage
    from aiter.moev2.migration import a4w4, a8w4, a16wi4

    def resolve(path, p, row=None):
        _patch_lookup(monkeypatch, lambda _: row)
        return resolver.resolve(p, path.SEGMENTS)

    def row(block_m, kn1, kn2):
        return {"block_m": block_m, "ksplit": 0, "run_1stage": 0, "nt": 0} | {
            "kernelName1": kn1,
            "kernelName2": kn2,
        }

    fp4 = "flydsl_moe1_afp4_wfp4_bf16_t32x64x256_w4"
    fp8 = "flydsl_moe1_afp8_wfp4_bf16_t32x128x256_w2_gui"
    opus2 = "opus_moe2_afp8_wfp4_atomic_t32x128x256_sbm32_occ1_cache_b3_ws2"
    ck1 = (
        "moe_ck2stages_gemm1_256x32x128x128_1x4_MulABScaleShuffled_v3_Nswizzle0_"
        "Quant3_MulRoutedWeight1_silu_FP4X2_FP4X2_B16"
    )
    ck2 = (
        "moe_ck2stages_gemm2_64x32x32x128_1x1_MulABScaleExpertWeightShuffled_v1_"
        "Nswizzle0_Quant3_MulRoutedWeight1_FP4X2_FP4X2_B16"
    )
    a4w4_p = _mx_problem(dtypes.fp4x2, dtypes.fp4x2, doweight=True, is_shuffled=True)
    a8w4_p = _a8w4(
        ActivationType.Silu, doweight=True, is_shuffled=True, **_interleaved()
    )
    cases = (
        (a4w4, a4w4_p, row(32, fp4, "flydsl_moe2_afp4_wfp4_bf16_t32x256x256_atomic")),
        (a4w4, a4w4_p, row(32, fp4 + "_fp4", "flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic_bnt2")),
        (a8w4, a8w4_p, row(32, fp8, opus2)),
        (a8w4, a8w4_p, row(32, fp8 + "_fp8", opus2.replace("_moe2_", "_moe2_layout_"))),
        # Faults on legacy and v2 alike (todo 5.5).
        (a8w4, a8w4_p, row(32, fp8 + "_fp8", "cktile_a8w4_bm32")),
    )  # fmt: skip
    for path, p, tuned_row in cases:
        res = resolve(path, p, tuned_row)
        assert res.plan.source == "tuned", (tuned_row, res.declined)
        reasons = coverage.param_reasons(p, res.plan)
        assert all(reason is None for _, reason in reasons), (tuned_row, reasons)
        assert res.metadata.stage1.keywords["kernelName"] == tuned_row["kernelName1"]
        kernels = {c.params.get("kernel") for c in res.plan.segments}
        assert tuned_row["kernelName2"] in kernels, (tuned_row, kernels)
    # The named instance applies the weights: neither side finds it in the CK module
    # built for stage 1 weights, and both run its heuristic instance.
    res = resolve(a4w4, a4w4_p, row(32, fp4 + "_fp4", ck2))
    assert res.plan.source == "tuned", res.declined
    reasons = coverage.param_reasons(a4w4_p, res.plan)
    assert [(s.name, r) for s, r in reasons] == [
        ("flydsl.gemm1_q", None),
        ("ck.gemm2", "not a candidate"),
    ]
    # Wrong output on legacy and v2 alike (todo 5.72).
    fly2 = "flydsl_moe2_afp4_wfp4_bf16_t32x256x256_atomic"
    res = resolve(a4w4, a4w4_p, row(32, ck1, fly2))
    assert res.plan.source == "tuned", res.declined
    assert [c.segment.name for c in res.plan.segments][-1] == "flydsl.gemm2"
    assert {ck1, fly2} <= {c.params.get("kernel") for c in res.plan.segments}
    # The layout GEMM2s leave doweight out: legacy runs the row.
    layout2 = "flydsl_moe2_layout_afp4_wfp4_bf16_t32x128x128_atomic_sbm32"
    plain = _mx_problem(dtypes.fp4x2, dtypes.fp4x2, is_shuffled=True)
    assert resolve(a4w4, plain, row(32, fp4 + "_fp4", layout2)).plan.source == "tuned"
    res = resolve(a4w4, a4w4_p, row(32, fp4 + "_fp4", layout2))
    assert res.declined
    # Untuned, the MXFP4 FlyDSL default stays without doweight, as legacy's.
    for doweight, family in ((False, "flydsl"), (True, "cktile")):
        p = _mx_problem(
            dtypes.fp4x2,
            dtypes.fp4x2,
            ActivationType.Swiglu,
            doweight=doweight,
            is_shuffled=True,
        )
        names = [c.segment.name for c in resolve(a4w4, p).plan.segments]
        assert names[2:] == [f"{family}.gemm1", "quant.inter", f"{family}.gemm2"]
    # Legacy's untuned a16wi4 fallback runs doweight without the routing weights
    # (todo 5.70): declined.
    p = _a16wi4_problem(doweight=True)
    assert a16wi4.takes(p)
    assert resolve(a16wi4, p).declined == "no feasible plan"


def test_mxmoe_param_space_pairs_the_legacy_stages_by_block_m():
    from aiter.moev2.segments import mxfp4
    from aiter.ops.flydsl.mxfp4_gemm1_kernels import _assert_supported
    from aiter.ops.flydsl.mxfp4_kname import (
        _parse_mxfp4_g1_kname,
        parse_flydsl_v2_gemm2_kernel,
    )

    a4w4 = _mx_problem(dtypes.fp4x2, dtypes.fp4x2, ActivationType.Swiglu)
    gemm1, quant, gemm2 = (s.param_space(a4w4) for s in _mxmoe_segments())
    assert {p["block_m"] for p in gemm1} == {32, 64, 128}
    assert {p["block_m"] for p in quant} == {16}
    for p in gemm1 + quant:
        g1 = _parse_mxfp4_g1_kname(p["kernel"])
        assert g1["BM"] == p["block_m"] and g1["act"] == "swiglu"
        assert g1["inline_quant"] is (p["block_m"] == 16)
        fields = (g1["BM"], g1["BN"], g1["use_nt"], g1["inline_quant"])
        fields += (g1["prefetch_hidden"], g1["act"], g1["k_wave"], g1["xcd_swizzle"])
        assert mxfp4._mxmoe_g1_name("fp4", *fields, g1["num_waves"]) == p["kernel"]
    assert {_parse_mxfp4_g1_kname(p["kernel"])["xcd_swizzle"] for p in gemm1} == {
        0,
        2,
        4,
    }
    assert {p["block_m"] for p in gemm2} == {16, 32, 64, 128}
    for p in gemm2:
        assert parse_flydsl_v2_gemm2_kernel(p["kernel"])["tile_m"] == p["block_m"]

    # A stage 1 variant runs at inter_dim 192, no layout GEMM2 does: legacy pairs none.
    no_stage2 = _mx_problem(dtypes.fp4x2, dtypes.fp4x2, inter_dim=192)
    _assert_supported(
        D_HIDDEN=7168, D_INTER=192, BM=128, BN=128, BK=256, use_nt=False,
        inline_quant=False, prefetch_hidden=False, act="silu", situ_beta=4.0,
        situ_linear_beta=25.0, num_waves=4, k_wave=1, native_scale_layout=False,
    )  # fmt: skip
    for segment in _mxmoe_segments():
        assert segment.accepts(no_stage2) and segment.param_space(no_stage2) == ()


def test_mxmoe_param_space_lists_a8w4_without_block_m_16():
    from aiter.moev2.segments import mxfp4
    from aiter.ops.flydsl.mxfp4_kname import (
        _parse_mxfp4_g1_kname,
        parse_flydsl_v2_gemm2_kernel,
    )

    a8w4 = _mx_problem(dtypes.fp8, dtypes.fp4x2, ActivationType.Swiglu)
    gemm1, raw, gemm2 = (s.param_space(a8w4) for s in _mxmoe_segments())
    assert gemm1 and gemm2 and 16 not in {p["block_m"] for p in gemm1 + raw + gemm2}
    for p in gemm1 + raw:
        g1 = _parse_mxfp4_g1_kname(p["kernel"])
        assert g1["a_dtype"] == "fp8" and g1["out_dtype"] == "fp8"
    for p in gemm2:
        assert parse_flydsl_v2_gemm2_kernel(p["kernel"])["a_dtype"] == "fp8"
    assert mxfp4.MxmoeGemm1Unsorted().param_space(a8w4) == ()


def test_mxmoe_param_space_lists_none_where_no_tuned_row_runs_as_timed():
    from aiter.ops.moe_mxfp4_aux import is_mxfp4_moe_shape_supported

    cases = {
        "fp16 output": _mx_problem(dtypes.fp4x2, dtypes.fp4x2, out=dtypes.fp16),
        "no kernel": _mx_problem(dtypes.fp4x2, dtypes.fp4x2, ActivationType.Gelu),
        "aux shape": _a4w4_problem(token=64, shape=(4096, 1024, 100, 3)),
    }
    assert not is_mxfp4_moe_shape_supported(100, 4096, 1024, 3)
    doweight = _mx_problem(dtypes.fp4x2, dtypes.fp4x2, doweight=True)
    for segment in _mxmoe_segments():
        for name, problem in cases.items():
            assert segment.accepts(problem), name
            assert segment.param_space(problem) == (), name
        assert not segment.accepts(doweight)
        assert segment.param_space(doweight) == ()


def test_mxmoe_candidates_resolve_to_their_segments(monkeypatch):
    gemm1, quant, gemm2 = (
        s.param_space(_a4w4_problem(token=64, is_shuffled=True))
        for s in _mxmoe_segments()
    )
    stage2 = {p["block_m"]: p["kernel"] for p in gemm2}
    for stage1, owner in ((gemm1, "mxmoe.gemm1"), (quant, "mxmoe.gemm1_raw")):
        for block_m in sorted({p["block_m"] for p in stage1}):
            kernel1 = next(p["kernel"] for p in stage1 if p["block_m"] == block_m)
            row = {"block_m": block_m, "ksplit": 0, "run_1stage": 0}
            row |= {"kernelName1": kernel1, "kernelName2": stage2[block_m]}
            p = _a4w4_problem(token=64, is_shuffled=True)
            res = _a4w4_resolve(monkeypatch, p, row)
            assert res.plan.source == "tuned", (block_m, res.declined)
            names = res.plan.structure()[0]
            assert owner in names and "mxmoe.gemm2" in names
            assert res.metadata.block_m == block_m


def test_mxmoe_param_space_lists_the_hand_picked_pairs_for_their_keys(monkeypatch):
    from aiter.moev2.dispatch import coverage
    from aiter.moev2.segments import mxfp4

    gemm1, _, gemm2 = _mxmoe_segments()
    assert len(mxfp4.MXMOE_LISTED) == 8
    for key, (block_m, kernel1, kernel2) in mxfp4.MXMOE_LISTED.items():
        arch, cu_num, token, *shape, activation = key
        problem = functools.partial(
            _a4w4_problem, shape=tuple(shape), activation=activation, is_shuffled=True
        )
        p = problem(token)
        assert (p.arch, p.cu_num) == (arch, cu_num)
        stage1, stage2 = gemm1.param_space(p), gemm2.param_space(p)
        assert Params(kernel=kernel1, block_m=block_m) in stage1, key
        assert Params(kernel=kernel2, block_m=block_m) in stage2, key
        for space in (stage1, stage2):
            assert len({(c["kernel"], c["block_m"]) for c in space}) == len(space)
        later = problem(token + 1)
        assert Params(kernel=kernel2, block_m=block_m) not in gemm2.param_space(later)
        if kernel1.endswith(("_xcd1", "_xcd5", "_xcd6")):
            assert Params(kernel=kernel1, block_m=block_m) not in (
                gemm1.param_space(later)
            )
        row = {"block_m": block_m, "ksplit": 0, "run_1stage": 0}
        row |= {"kernelName1": kernel1, "kernelName2": kernel2}
        res = _a4w4_resolve(monkeypatch, p, row)
        assert res.plan.source == "tuned", (key, res.declined)
        reasons = coverage.param_reasons(p, res.plan)
        assert [s.name for s, _ in reasons] == ["mxmoe.gemm1", "mxmoe.gemm2"]
        assert all(reason is None for _, reason in reasons), (key, reasons)


def _fhmoe_segments():
    from aiter.moev2.segments import flydsl_fhmoe

    return (
        flydsl_fhmoe.FlydslFhmoeGemm1(),
        flydsl_fhmoe.FlydslFhmoeGemm1Quant(),
        flydsl_fhmoe.FlydslFhmoeGemm2(),
    )


# _fhmoe_key models gfx950 even when pytest collects the module on gfx942.
_HY4 = ((6144, 256, 257, 9), torch.float8_e4m3fn)
_DSV4 = ((7168, 384, 385, 7), dtypes.fp4x2)


def _fhmoe_key(contract, out=dtypes.bf16, doweight=False, pads=(0, 0), **kwargs):
    shape, q_w = contract
    args = (64, *shape, out, dtypes.fp8, q_w, QuantType.per_1x32, True)
    args += (ActivationType.Silu, doweight, *pads)
    kwargs = {**_interleaved(), "is_shuffled": True, **kwargs}
    return MoeProblem.from_legacy_key(*args, **kwargs, arch="gfx950", cu_num=256)


def _fhmoe_space(problem):
    """`{(stage, block_m): kernel names}` of the FHMoE segments."""
    out = collections.defaultdict(set)
    for segment in _fhmoe_segments():
        stage = 2 if ops.Op.GEMM2 in segment.covers else 1
        for p in segment.param_space(problem):
            out[stage, p["block_m"]].add(p["kernel"])
    return out


def test_fhmoe_param_space_contains_the_legacy_tuner_candidates():
    from moe_dispatch.param_space_checks import _tune_fhmoe

    tf = _tune_fhmoe()
    space = _fhmoe_space(api.fhmoe_problem(_fhmoe_key(_HY4)))
    assert {block_m for _, block_m in space} == {32, 64, 128}
    for block_m in (32, 64, 128):
        assert set(tf.stage1_candidates(block_m)) <= space[1, block_m]
        assert set(tf.stage2_candidates(block_m)) <= space[2, block_m]
    # Widened: unfused stage 1, stage 2 at any tile_n.
    assert any(not n.endswith("_fp8") for n in space[1, 32])
    assert set(tf.stage2_candidates(32)) < space[2, 32]


def test_fhmoe_param_space_lists_every_shipped_row():
    import csv

    from aiter.jit.core import AITER_CONFIGS

    with open(AITER_CONFIGS.AITER_CONFIG_FHMOE_FILE, newline="") as stream:
        rows = list(csv.DictReader(stream))
    spaces = {
        contract[0]: _fhmoe_space(api.fhmoe_problem(_fhmoe_key(contract)))
        for contract in (_HY4, _DSV4)
    }
    assert {r["q_dtype_w"] for r in rows} == {
        "torch.float8_e4m3fn",
        "torch.float4_e2m1fn_x2",
    }
    for r in rows:
        shape = tuple(int(r[f]) for f in ("model_dim", "inter_dim", "expert", "topk"))
        space, block_m = spaces[shape], int(r["block_m"])
        assert r["kernelName1"] in space[1, block_m], r
        assert r["kernelName2"] in space[2, block_m], r


def test_fhmoe_param_space_keeps_the_stage_1_geometry_the_table_checks():
    from aiter.ops.flydsl.moe_kernels import get_flydsl_kernel_params

    def k_waves(model_dim):
        p = api.fhmoe_problem(_fhmoe_key(((model_dim, 256, 257, 9), dtypes.fp8)))
        stage1 = (
            n
            for (stage, _), names in _fhmoe_space(p).items()
            if stage == 1
            for n in names
        )
        return {int(get_flydsl_kernel_params(n).get("k_wave", 1)) for n in stage1}

    assert k_waves(6144) == {1, 2, 4}
    assert k_waves(2304) == {1}  # 2304 / k_wave is no multiple of tile_k 256


def test_fhmoe_param_space_keeps_the_tiles_dividing_inter_dim():
    from aiter.ops.flydsl import moe_kernels

    space = _fhmoe_space(api.fhmoe_problem(_fhmoe_key(_DSV4)))
    tiles = {1: "tile_n", 2: "tile_k"}
    for stage, tile in tiles.items():
        registry = getattr(moe_kernels, f"get_flydsl_stage{stage}_kernels")
        assert any(384 % int(k[tile]) for k in registry("fp8", "fp4", "bf16").values())
        names = set().union(*(v for (s, _), v in space.items() if s == stage))
        params = map(moe_kernels.get_flydsl_kernel_params, names)
        assert names and not any(384 % int(k[tile]) for k in params), stage


def test_fhmoe_param_space_lists_none_outside_the_dedicated_table_contracts():
    from aiter.ops.flydsl.moe_common import GateMode

    separated = {"gate_mode": GateMode.SEPARATED.value, "gate_up_interleave": False}
    cases = {
        "fp16 output": _fhmoe_key(_HY4, out=dtypes.fp16),
        "intermediate pad": _fhmoe_key(_DSV4, pads=(0, 128)),
        "hidden pad": _fhmoe_key(_HY4, pads=(128, 0)),
        "MXFP4 at another shape": _fhmoe_key(((7168, 256, 257, 9), dtypes.fp4x2)),
        "separated fp8 x MXFP4": _fhmoe_key(_DSV4, **separated),
        "separated MXFP4": _a4w4_problem(shape=(7168, 384, 385, 7), **separated),
        "doweight": _fhmoe_key(_HY4, doweight=True),
    }
    for segment in _fhmoe_segments():
        for name, problem in cases.items():
            assert segment.param_space(api.fhmoe_problem(problem)) == (), name
        assert segment.param_space(_fhmoe_key(_HY4)) == ()  # no shared expert


def test_fhmoe_candidates_resolve_to_their_segments(monkeypatch):
    """One pair per `block_m` and stage 1 kind resolved; every pair of that kind
    passes the dedicated table's checks with the resolved metadata."""
    from aiter.moev2.migration import fhmoe
    from aiter.moev2.segments import flydsl_fhmoe
    from aiter.ops.flydsl.moe_common import GateMode

    def table_checks(contract, metadata):
        flydsl_fhmoe._validate_fhmoe_metadata_consistency(metadata)
        if contract == _DSV4:
            return flydsl_fhmoe._is_dsv4_i384_metadata(metadata)
        return flydsl_fhmoe._is_fhmoe_metadata_compatible(
            metadata,
            model_dim=6144,
            dtype=dtypes.bf16,
            q_dtype_a=dtypes.fp8,
            q_dtype_w=dtypes.fp8,
            gate_mode=GateMode.INTERLEAVE,
        )

    for contract in (_HY4, _DSV4):
        p = api.fhmoe_problem(_fhmoe_key(contract))
        space = _fhmoe_space(p)
        for stage, block_m in sorted(space):
            if stage == 2:
                continue
            kernel2 = min(space[2, block_m])
            for fused in (False, True):
                kernel1 = min(
                    n for n in space[1, block_m] if n.endswith("_fp8") is fused
                )
                row = {"block_m": block_m, "ksplit": 0}
                row |= {"kernelName1": kernel1, "kernelName2": kernel2}
                _patch_lookup(monkeypatch, lambda _, row=row: row)
                res = resolver.resolve(p, fhmoe.SEGMENTS)
                assert res.plan.source == "tuned", (row, res.declined)
                names = res.plan.structure()[0]
                if fused:
                    assert names[2:] == ("flydsl_fhmoe.gemm1_q", "flydsl_fhmoe.gemm2")
                else:
                    assert names[2:] == (
                        "flydsl_fhmoe.gemm1",
                        "quant.inter",
                        "flydsl_fhmoe.gemm2",
                    )
                assert res.metadata.block_m == block_m
                assert table_checks(contract, res.metadata)
                for n1 in space[1, block_m]:
                    if n1.endswith("_fp8") is not fused:
                        continue
                    for n2 in space[2, block_m]:
                        metadata = types.SimpleNamespace(
                            block_m=block_m,
                            fuse_quant=res.metadata.fuse_quant,
                            stage1=types.SimpleNamespace(keywords={"kernelName": n1}),
                            stage2=types.SimpleNamespace(keywords={"kernelName": n2}),
                        )
                        assert table_checks(contract, metadata), (n1, n2)


def _whole_graph_key(token=64, quant=QuantType.per_Token, arch="gfx942", **kwargs):
    """A key of the shipped whole-graph rows' shape (Qwen3-Next), with 80 CUs."""
    w = torch.bfloat16 if quant == QuantType.No else torch.float8_e4m3fnuz
    kwargs.setdefault("is_shuffled", True)
    activation = kwargs.pop("activation", ActivationType.Silu)
    out = kwargs.pop("out", dtypes.bf16)
    doweight, g1u1 = kwargs.pop("doweight", False), kwargs.pop("g1u1", True)
    w = kwargs.pop("w", w)
    args = (token, 2048, 512, 512, 10, out, w, w, quant, g1u1, activation, doweight)
    return MoeProblem.from_legacy_key(*args, 0, 0, **kwargs, arch=arch, cu_num=80)


def _whole_graph_configs(p):
    """`{(config, block_m)}` of `impl.whole_graph` for `p`, on its arch."""
    from moe_dispatch.arch_sim import simulated_arch

    from aiter.moev2.segments import whole_graph

    with simulated_arch("gfx942_cu80" if p.arch == "gfx942" else p.arch):
        return {
            (c["kernel"].split("__", 2)[2], c["block_m"])
            for c in whole_graph.WholeGraph().param_space(p)
        }


def test_whole_graph_param_space_lists_the_e2e_tune_configs():
    from aiter.ops.flydsl.fused_moe_gfx942 import Config, get_tune_space

    space = set(get_tune_space())
    direct, decode = "16_16_16_False_True:default:0", "16_16_16_False:default:0"
    fp8 = _whole_graph_configs(_whole_graph_key(token=4))
    assert {c for c, _ in fp8} == space  # every config runs this shape
    assert all(block_m == Config.from_string(c).BLOCK_M for c, block_m in fp8)
    per_tensor = _whole_graph_configs(_whole_graph_key(4, QuantType.per_Tensor))
    assert per_tensor == fp8
    # Direct decoding takes 2 to 8 tokens; the decode configs raise over 256 tokens.
    assert {c for c, _ in _whole_graph_configs(_whole_graph_key())} == space - {direct}
    assert {c for c, _ in _whole_graph_configs(_whole_graph_key(token=512))} == (
        space - {direct, decode, "16_128_64_False:default:0"}
    )
    # bf16 prefill takes BLOCK_K 64 or 128 and no specialized Down path.
    bf16 = {c for c, _ in _whole_graph_configs(_whole_graph_key(quant=QuantType.No))}
    assert bf16 == {
        decode,
        "16_128_64_False:default:0",
        "32_128_128_True:default:0",
        "64_256_128_True:default:0",
        "64_128_128_True:default:0",
    }
    # The shape probe: compact Down needs inter_dim in {192, 256, 384, 512, 640}.
    wide = _whole_graph_key()
    wide = dataclasses.replace(
        wide, shape=dataclasses.replace(wide.shape, inter_dim=768)
    )
    assert not any("8x1_compact" in c for c, _ in _whole_graph_configs(wide))
    assert any("1x4_64x256" in c for c, _ in _whole_graph_configs(wide))
    # The probe charges per-token scales to per-tensor too: at inter_dim 896 the
    # specialized Down paths exceed its LDS budget, though they would run.
    narrow = _whole_graph_key(quant=QuantType.per_Tensor)
    narrow = dataclasses.replace(
        narrow, shape=dataclasses.replace(narrow.shape, inter_dim=896)
    )
    assert not any(":default:" not in c for c, _ in _whole_graph_configs(narrow))
    assert _whole_graph_configs(narrow)


def test_whole_graph_param_space_keeps_the_decode_config_where_it_runs():
    decode = "16_16_16_False:default:0"

    def lists_decode(token=64, model_dim=2048, inter_dim=512):
        p = _whole_graph_key(token=token)
        shape = dataclasses.replace(p.shape, model_dim=model_dim, inter_dim=inter_dim)
        return decode in {
            c for c, _ in _whole_graph_configs(dataclasses.replace(p, shape=shape))
        }

    assert lists_decode(token=1) and lists_decode(token=256)
    assert not lists_decode(token=257)
    # Its split-K kernels assert model_dim % 256 (gate/up) and inter_dim % 64 (Down).
    assert lists_decode(model_dim=2304) and lists_decode(inter_dim=448)
    assert not lists_decode(model_dim=2880)
    assert not lists_decode(inter_dim=96)


def test_whole_graph_param_space_lists_block_scale_and_gelu_where_the_backend_runs():
    prefill = {
        ("32_128_128_True:default:0", 32),
        ("64_128_128_True:default:0", 64),
        ("64_256_128_True:default:0", 64),
    }
    block_scale = functools.partial(_whole_graph_key, quant=QuantType.per_1x128)
    # Block scales fold on the prefill Gate/Up with BLOCK_K 128 and the default
    # Down, or in the batch-1 kernels.
    assert _whole_graph_configs(block_scale()) == prefill
    assert _whole_graph_configs(block_scale(token=1)) == prefill | {
        ("16_16_16_False:default:0", 16)
    }
    assert _whole_graph_configs(block_scale(token=4)) == prefill | {
        ("16_16_16_False_True:default:0", 16)
    }
    # The block-scaled batch-1 kernels have no SwiGLU.
    swiglu = ActivationType.Swiglu
    assert _whole_graph_configs(block_scale(token=4, activation=swiglu)) == prefill
    # A tuned GELU row is keyed on GELU, which dispatch runs on the gfx942 backend.
    gelu = ActivationType.Gelu
    assert _whole_graph_configs(block_scale(token=4, activation=gelu)) == (
        _whole_graph_configs(block_scale(token=4))
    )
    assert _whole_graph_configs(_whole_graph_key(activation=gelu)) == (
        _whole_graph_configs(_whole_graph_key())
    )


def test_whole_graph_param_space_lists_every_shipped_row():
    import csv

    from aiter.jit.utils.chip_info import gfx_from_cu_num
    from aiter.ops.flydsl.fused_moe_gfx942 import Config, get_tune_space

    space = set(get_tune_space())
    names = {"torch": torch, "ActivationType": ActivationType, "QuantType": QuantType}
    rows = []
    for path in sorted((_REPO / "aiter" / "configs").rglob("*fmoe*.csv")):
        with open(path, newline="") as stream:
            rows += [
                r
                for r in csv.DictReader(stream)
                if r.get("kernelName1", "").startswith("impl__")
            ]
    assert rows
    for r in rows:
        fields = ("token", "model_dim", "inter_dim", "expert", "topk")
        args = tuple(int(r[f]) for f in fields)
        args += tuple(eval(r[f], names) for f in ("dtype", "q_dtype_a", "q_dtype_w"))
        args += (eval(r["q_type"], names), bool(int(r["use_g1u1"])))
        args += (eval(r["act_type"], names), bool(int(r["doweight_stage1"])), 0, 0)
        cu_num = int(r["cu_num"])
        gfx = r.get("gfx") or gfx_from_cu_num(cu_num)
        p = MoeProblem.from_legacy_key(*args, is_shuffled=True, arch=gfx, cu_num=cu_num)
        config = r["kernelName1"].split("__", 2)[2]
        # Rows e2e_tune does not write (doweight, block-scale options outside its
        # space, a block_m other than the config's) are row_params_checks' to count.
        tuner_row = (
            "doweight_stage1" not in p.features
            and config in space
            and int(r["block_m"]) == Config.from_string(config).BLOCK_M
        )
        if tuner_row:
            assert (config, int(r["block_m"])) in _whole_graph_configs(p), r


def test_whole_graph_param_space_lists_none_where_no_row_runs():
    from aiter.ops.flydsl.moe_common import GateMode

    cases = {
        "gfx1201": _whole_graph_key(arch="gfx1201", quant=QuantType.No),
        "OCP fp8 on gfx950": _whole_graph_key(arch="gfx950", w=dtypes.fp8),
        "int8": _whole_graph_key(w=dtypes.i8),
        "fp16 output": _whole_graph_key(out=dtypes.fp16),
        "GeluTanh": _whole_graph_key(activation=ActivationType.GeluTanh),
        "g1u0": _whole_graph_key(g1u1=False),
        "doweight": _whole_graph_key(doweight=True),
        "EP": _whole_graph_key(is_ep=True),
        "unshuffled": _whole_graph_key(is_shuffled=False),
        "interleaved": _whole_graph_key(gate_mode=GateMode.INTERLEAVE),
    }
    for name, p in cases.items():
        assert _whole_graph_configs(p) == set(), name
    assert {
        c
        for c, _ in _whole_graph_configs(
            _whole_graph_key(arch="gfx950", quant=QuantType.No)
        )
    }


def test_whole_graph_candidates_resolve_to_the_implementation(monkeypatch):
    from moe_dispatch.arch_sim import simulated_arch

    from aiter.moev2.migration import a8w8_blockscale, a8w8_pt, a8w8_ptok, a16w16

    cases = (
        ("gfx942_cu80", _whole_graph_key(), a8w8_ptok),
        ("gfx942_cu80", _whole_graph_key(quant=QuantType.per_Tensor), a8w8_pt),
        ("gfx942_cu80", _whole_graph_key(4, QuantType.per_1x128), a8w8_blockscale),
        ("gfx950", _whole_graph_key(arch="gfx950", quant=QuantType.No), a16w16),
    )
    for arch, p, path in cases:
        configs = _whole_graph_configs(p)
        assert configs, arch
        with simulated_arch(arch):
            for config, block_m in sorted(configs):
                name = f"impl__flydsl_gfx942__{config}"
                row = {"block_m": block_m, "ksplit": 0, "run_1stage": 0}
                row |= {"kernelName1": name, "kernelName2": ""}
                _patch_lookup(monkeypatch, lambda _, row=row: row)
                res = resolver.resolve(p, path.SEGMENTS)
                assert res.plan.source == "tuned", (arch, config, res.declined)
                assert res.plan.structure()[0] == ("impl.whole_graph",)
                assert res.plan.segments[0].params["kernel"] == name
                assert (res.metadata.block_m, res.metadata.ksplit) == (block_m, 0)
                assert res.metadata.full_impl is not None


def test_a_gelu_whole_graph_row_runs_where_it_is_keyed_on_gelu(monkeypatch):
    """A gfx942 whole-graph row runs a GELU call only when keyed on GELU: a tuner's
    candidate or plan-file row, or a table row at the call's activation; one found
    through the activation-agnostic table is discarded, as legacy discards it."""
    from moe_dispatch.arch_sim import simulated_arch

    from aiter.moev2.dispatch import tuned_table
    from aiter.moev2.migration import a8w8_ptok
    from aiter.moev2.tuning import candidates as tc

    p = _whole_graph_key(activation=ActivationType.Gelu)
    with simulated_arch("gfx942_cu80"):
        found, _ = tc.structures(p, a8w8_ptok.SEGMENTS)
        (s,) = [s for s in found if s.name == "impl.whole_graph"]
        combo = next(s.combinations())
        built = resolver.build(p, s.structure, combo)
        assert built.plan is not None, built.declined
        row = resolver.candidate_row(s.structure, combo)
        for exact in (True, False):
            monkeypatch.setattr(
                tuned_table,
                "lookup",
                lambda q, exact=exact: tuned_table.Found(
                    cells=dict(row), tier=q.shape.m, exact=exact
                ),
            )
            res = resolver.resolve(p, a8w8_ptok.SEGMENTS)
            assert (res.plan.structure()[0] == ("impl.whole_graph",)) is exact, exact
        tuner = ((tuple(x.name for x in s.structure), combo),)
        monkeypatch.setattr(
            tuned_table, "lookup", lambda q: tuned_table.Found(tuner=tuner)
        )
        res = resolver.resolve(p, a8w8_ptok.SEGMENTS)
        assert res.plan.structure()[0] == ("impl.whole_graph",)
        assert res.plan.segments[0].params["kernel"] == row["kernelName1"]


def test_a_zero_token_call_on_a_whole_graph_row_returns_an_empty_output(monkeypatch):
    """The dummy step of an idle data-parallel rank: the lookup rounds 0 tokens up to
    the 1-token row, whose whole-graph kernels plan for at least one token, so the
    segment answers without launching them, as legacy `_fused_moe_impl` does (#9553)."""
    from aiter.moev2 import hooks as v2_hooks
    from aiter.moev2.segments import whole_graph

    class Call(dict):
        model_dim, activation, quant_type = 6144, ActivationType.Silu, QuantType.No
        dtype, gate_mode = dtypes.bf16, None

        def __missing__(self, name):
            return None

    launched = []
    monkeypatch.setattr(v2_hooks, "record_kernel", lambda *a: launched.append(a))
    run = types.SimpleNamespace(
        c=Call(w1=torch.empty(0, dtype=dtypes.bf16)),
        metadata=types.SimpleNamespace(
            full_impl=lambda request: launched.append(1), ksplit=0
        ),
        block_size_M=None,
        q_dtype_a=dtypes.bf16,
        token_num=0,
        dtype=dtypes.bf16,
        device=torch.device("cpu"),
        values={},
    )
    whole_graph.WholeGraph().execute(run, Params(kernel="impl__x__y"))
    assert launched == []
    out = run.values["out"]
    assert (out.shape, out.dtype, out.device) == ((0, 6144), dtypes.bf16, run.device)


def _a8w4(activation=ActivationType.Swiglu, **kwargs):
    return _mx_problem(dtypes.fp8, dtypes.fp4x2, activation, **kwargs)


def _interleaved():
    from aiter.ops.flydsl.moe_common import GateMode

    return {"gate_mode": GateMode.INTERLEAVE.value, "gate_up_interleave": True}


def test_cktile_param_space_lists_what_legacy_runs():
    from aiter.moev2.segments import ck_tile

    gemm1, gemm2 = ck_tile.CktileGemm1(), ck_tile.CktileGemm2()
    stage2 = {("cktile_a8w4_bm32", 32), ("cktile_a8w4_bm64", 64)}
    interleaved = _a8w4(**_interleaved())
    params = ck_tile.CKTILE_A8W4_STAGE1
    assert gemm1.param_space(interleaved) == (params,)
    assert gemm1.owns(kernel_names.parse(params["kernel"]))
    branch = ck_tile.cktile_branch(interleaved, params["ksplit"], tuned_row=True)
    assert (branch.block_m, branch.ksplit) == (params["block_m"], params["ksplit"])
    assert branch.options["split_k"] == 1
    assert {(p["kernel"], p["block_m"]) for p in gemm2.param_space(interleaved)} == (
        stage2
    )
    p = _a8w4(ActivationType.Silu, **_interleaved())
    assert gemm1.param_space(p) == ()
    assert {(q["kernel"], q["block_m"]) for q in gemm2.param_space(p)} == stage2


def test_cktile_lists_nothing_for_fp8_activations_with_separated_gate_up():
    """On gfx950 legacy raises for fp8 activations with gate/up FlyDSL's fp8 stage 1
    does not read, where its CK-Tile split-K branch used to take them: CK-Tile lists
    neither stage for them and declines their alias rows."""
    from moe_dispatch.keys import _variant_kwargs

    from aiter.moev2.segments import ck_tile

    gemm1, gemm2 = ck_tile.CktileGemm1(), ck_tile.CktileGemm2()
    standard = _variant_kwargs("standard", ActivationType.Swiglu)
    interleave_gate = {**_interleaved(), "gate_up_interleave": False}
    alias = {"kernelName1": kernel_names.CKTILE_ALIAS}
    alias["kernelName2"] = kernel_names.CKTILE_ALIAS
    for p in (
        _a8w4(),
        _a8w4(**standard),
        _a8w4(doweight=True, **standard),
        _a8w4(**interleave_gate),
    ):
        assert gemm1.param_space(p) == gemm2.param_space(p) == ()
        assert gemm1.declines_row(p, alias).endswith("(legacy raises)")


def test_cktile_param_space_lists_none_where_dispatch_discards_the_row():
    from aiter.moev2.segments import ck_tile

    unsafe = _a8w4(inter_dim=384, **_interleaved())
    for segment in (ck_tile.CktileGemm1(), ck_tile.CktileGemm2()):
        assert segment.accepts(unsafe)
        assert segment.param_space(unsafe) == ()


def test_cktile_param_space_lists_the_alias_row_for_a16w4_swiglu(monkeypatch):
    from aiter.moev2.dispatch import coverage
    from aiter.moev2.migration import a16w4 as path
    from aiter.moev2.segments import ck_tile

    gemm1, gemm2 = ck_tile.CktileGemm1(), ck_tile.CktileGemm2()
    alias = kernel_names.CKTILE_ALIAS
    row = {"block_m": 16, "ksplit": 0, "run_1stage": 0}
    row |= {"kernelName1": alias, "kernelName2": alias}
    _patch_lookup(monkeypatch, lambda _: row)
    interleave_gate = {**_interleaved(), "gate_up_interleave": False}
    layouts = (({}, 2), (_interleaved(), 1), (interleave_gate, 2))
    for (kwargs, split_k), (token, block_m) in itertools.product(
        layouts, ((64, 16), (2048, 32), (16384, 64))
    ):
        p = _mx_problem(dtypes.bf16, dtypes.fp4x2, ActivationType.Swiglu, **kwargs)
        p = dataclasses.replace(p, shape=dataclasses.replace(p.shape, m=token))
        (stage1,) = gemm1.param_space(p)
        assert stage1 == Params(kernel=alias, block_m=block_m, ksplit=0)
        assert gemm2.param_space(p) == (Params(kernel=alias, block_m=block_m),)
        res = resolver.resolve(p, path.SEGMENTS)
        assert res.plan.source == "tuned", res.declined
        names = [c.segment.name for c in res.plan.segments]
        assert {"cktile.gemm1", "cktile.gemm2"} <= set(names)
        assert res.metadata.block_m == block_m
        assert res.metadata.stage1.keywords["split_k"] == split_k
        reasons = coverage.param_reasons(p, res.plan)
        assert [s.name for s, _ in reasons] == ["cktile.gemm1", "cktile.gemm2"]
        assert all(reason is None for _, reason in reasons), reasons
    for p in (
        _mx_problem(dtypes.bf16, dtypes.fp4x2, ActivationType.Situv2),
        _mx_problem(dtypes.bf16, dtypes.fp4x2, ActivationType.Swiglu, inter_dim=384),
        _mx_problem(
            dtypes.bf16, dtypes.fp4x2, ActivationType.Swiglu, gate_up_interleave=True
        ),
    ):
        for segment in (gemm1, gemm2):
            assert segment.accepts(p)
            assert segment.param_space(p) == ()
    # With doweight_stage1 the bf16 CK-Tile stages fault on legacy (todo 5.5).
    dw = _mx_problem(dtypes.bf16, dtypes.fp4x2, ActivationType.Swiglu, doweight=True)
    assert not gemm1.accepts(dw) and not gemm2.accepts(dw)


def test_opus_param_space_follows_the_legacy_filters():
    from aiter.moev2.segments import opus

    gemm1, layout1, gemm2 = opus.OpusGemm1(), opus.OpusGemm1Layout(), opus.OpusGemm2()
    p = _a8w4()
    stage1 = gemm1.param_space(p)
    assert stage1 and layout1.param_space(p) == stage1
    assert all(q["block_m"] in (16, 32, 64, 128) for q in stage1)
    names = {q["kernel"] for q in gemm2.param_space(p)}
    plain = {n for n in names if not n.startswith("opus_moe2_layout_")}
    assert plain and names == plain | {
        n.replace("opus_moe2_", "opus_moe2_layout_", 1) for n in plain
    }
    for no_stage1 in (_a8w4(out=dtypes.fp16), _a8w4(doweight=True)):
        assert gemm1.param_space(no_stage1) == ()
        assert layout1.param_space(no_stage1) == ()
    assert gemm2.param_space(_a8w4(out=dtypes.fp16))
    assert gemm2.param_space(_a8w4(doweight=True)) == gemm2.param_space(p)


def test_opus_gemm2_reads_the_intermediate_its_name_names():
    from aiter.moev2.segments import mxfp4, opus

    gemm2, p = opus.OpusGemm2(), _a8w4()
    for name in sorted({q["kernel"] for q in gemm2.param_space(p)}):
        for kernel1 in ("opus_moe1_x", "moe_ck2stages_gemm1_x"):
            params = Params(kernel=name, kernel1=kernel1)
            assert (
                gemm2.reads_with(p, params)[1].fmt == mxfp4.mx_inter("fp8") == p.act_in
            )
            fp4 = Params(kernel=name.replace("_afp8_", "_afp4_", 1), kernel1=kernel1)
            assert gemm2.reads_with(p, fp4)[1].fmt == mxfp4.mx_inter("fp4") != p.act_in


def _fmoe_problem(
    activation=ActivationType.Silu,
    q=None,
    quant=QuantType.per_Token,
    doweight=False,
    arch="gfx950",
    out=dtypes.bf16,
    g1u1=True,
):
    q = dtypes.fp8 if q is None else q
    args = (64, 7168, 256, 256, 8, out, q, q, quant, g1u1, activation, doweight, 0, 0)
    cu_num = 256 if arch == "gfx950" else 304
    return MoeProblem.from_legacy_key(*args, arch=arch, cu_num=cu_num)


def test_asm_1stage_param_space_reads_the_1stage_tables(monkeypatch, tmp_path):
    import aiter.jit.core
    from aiter.moev2.segments import asm

    one_stage = asm.AsmFmoe1Stage()
    space = one_stage.param_space(_fmoe_problem())
    assert space and {p["block_m"] for p in space} == {32}
    for p in space:
        assert (
            p["kernel"]
            .split("aiter", 1)[1][2:]
            .startswith("fmoe_bf16_pertokenFp8_g1u1_")
        )
        assert "tkw1" not in p["kernel"] and "multix" not in p["kernel"]
        assert 256 % int(p["kernel"].rsplit("x", 1)[1][:-1]) == 0
        assert p["xbf16"] is False and p["flat"] == 0
    tkw1 = one_stage.param_space(_fmoe_problem(doweight=True))
    assert tkw1 and all("_tkw1_" in p["kernel"] for p in tkw1)
    blockscale = one_stage.param_space(_fmoe_problem(quant=QuantType.per_1x128))
    assert {p["xbf16"] for p in blockscale} == {False, True}
    for p in blockscale:
        table = "blockscaleBf16" if p["xbf16"] else "blockscaleFp8"
        assert f"fmoe_bf16_{table}_g1u1_" in p["kernel"]
    assert {p["flat"] for p in blockscale} > {0}
    monkeypatch.setattr(aiter.jit.core, "AITER_ASM_DIR", str(tmp_path))
    assert one_stage.param_space(_fmoe_problem()) == ()


def test_asm_1stage_runs_the_formats_only_a_tuned_row_reaches(monkeypatch):
    from aiter.moev2.dispatch import ranking
    from aiter.moev2.migration import a8w8_blockscale, a8w8_ptok
    from aiter.moev2.segments import asm

    one_stage, default_1stage = asm.AsmFmoe1Stage(), ranking.PREDICATES["fmoe_1stage"]
    for arch, keys in asm.FMOE_1STAGE_TUNED_KEYS.items():
        for activation, quant, out, q, _q_w, g1u1, doweight in keys:
            if quant == QuantType.per_1x32:
                # Post-reduction rows and the gfx942 a8w4 kernel:
                # test_post_reduction_rows_run_on_their_sort_as_legacy and
                # test_gfx942_a8w4_rows_against_legacy.
                continue
            q = dtypes.fp8 if q == "fp8" else q
            p = _fmoe_problem(activation, q, quant, doweight, arch, out, g1u1)
            segments = (
                a8w8_blockscale if quant == QuantType.per_1x128 else a8w8_ptok
            ).SEGMENTS
            assert one_stage.accepts(p) and not default_1stage(p), (arch, p)
            _patch_lookup(monkeypatch, lambda problem: None)
            res = resolver.resolve(p, segments)
            assert "asm.fmoe_1stage" not in res.plan.structure()[0], (arch, p)
            params = one_stage.param_space(p)[0]
            row = {
                **_ROW_1STAGE,
                "block_m": params["block_m"],
                "kernelName1": params["kernel"],
                "xbf16": int(params.get("xbf16", False)),
                "flat": float(params.get("flat", 0)),
            }
            _patch_lookup(monkeypatch, lambda problem, row=row: row)
            res = resolver.resolve(p, segments)
            assert res.plan.structure()[0][-1] == "asm.fmoe_1stage", (arch, p)
            assert res.metadata.stage1.keywords["kernelName"] == params["kernel"]
    assert default_1stage(_fmoe_problem(doweight=True))


def test_asm_1stage_param_space_lists_none_where_no_tuned_row_runs():
    from aiter.moev2.segments import asm

    one_stage = asm.AsmFmoe1Stage()
    for p in (
        _fmoe_problem(q=dtypes.i8, doweight=True),
        _fmoe_problem(out=dtypes.fp16),
        _fmoe_problem(g1u1=False),
        _fmoe_problem(quant=QuantType.per_Tensor),
        _fmoe_problem(ActivationType.Gelu, quant=QuantType.per_1x128, arch="gfx1201"),
        _mx_problem(dtypes.fp4x2, dtypes.fp4x2, arch="gfx942"),
        _mx_problem(dtypes.fp4x2, dtypes.fp4x2, ActivationType.Gelu),
        _mx_problem(dtypes.fp8, dtypes.fp4x2),
    ):
        assert one_stage.param_space(p) == ()


def test_asm_1stage_param_space_lists_post_reduce_for_mxfp4_at_its_tile():
    from aiter.moev2.execute.metadata import AsmMoeMode
    from aiter.moev2.segments import asm

    one_stage = asm.AsmFmoe1Stage()
    space = one_stage.param_space(_mx_problem(dtypes.fp4x2, dtypes.fp4x2))
    space = [p for p in space if p["flat"] == AsmMoeMode.POST_REDUCE]
    assert len(space) == 2
    wide = one_stage.param_space(_mx_problem(dtypes.fp4x2, dtypes.fp4x2, inter_dim=512))
    assert all(p["flat"] != AsmMoeMode.POST_REDUCE for p in wide)
    for p in space:
        assert p["block_m"] == 256
        assert p["kernel"].startswith("fmoe_bf16_pertokenMXfp4_g1u1_silu_prefill")
        assert p["xbf16"] is False


# A SiTUv2 call as legacy runs its 1-stage rows: unshuffled weights, default betas.
_SITUV2_UNSHUFFLED = {
    "is_shuffled": False,
    "situ_beta": DEFAULT_SITUV2_BETA,
    "situ_linear_beta": DEFAULT_SITUV2_LINEAR_BETA,
}


def test_asm_1stage_param_space_lists_the_tables_legacy_does_not_time(monkeypatch):
    from aiter.moev2.execute.metadata import AsmMoeMode
    from aiter.moev2.segments import asm

    one_stage = asm.AsmFmoe1Stage()
    post_reduce = AsmMoeMode.POST_REDUCE
    fp4 = one_stage.param_space(_mx_problem(dtypes.fp4x2, dtypes.fp4x2))
    assert {(p["flat"], p["xbf16"]) for p in fp4} == {
        (0, False),
        (1, True),
        (2, True),
        (post_reduce, False),
    }
    for p in (p for p in fp4 if p["flat"] != post_reduce):
        assert "_pertokenMXfp4_g1u1_" in p["kernel"] and "_silu_" in p["kernel"]
        assert p["block_m"] == (16 if p["flat"] else 32)
        if p["flat"] != AsmMoeMode.EMSORT:  # its tile is `16xstk`
            assert 256 % int(p["kernel"].rsplit("x", 1)[1][:-1]) == 0
    situ_problem = _mx_problem(
        dtypes.bf16, dtypes.fp4x2, ActivationType.Situv2, inter_dim=384
    )
    # Dispatch discards a SiTUv2 row on preshuffled weights.
    assert one_stage.param_space(situ_problem) == ()
    situ = one_stage.param_space(
        _mx_problem(
            dtypes.bf16,
            dtypes.fp4x2,
            ActivationType.Situv2,
            inter_dim=384,
            **_SITUV2_UNSHUFFLED,
        )
    )
    assert {p["flat"] for p in situ} == {1, 2}
    swiglu = one_stage.param_space(
        _mx_problem(dtypes.bf16, dtypes.fp4x2, ActivationType.Swiglu)
    )
    assert {(p["flat"], p["xbf16"]) for p in swiglu} == {(1, True)}
    assert all("_swiglu_oai_" in p["kernel"] for p in swiglu)
    assert all(p["xbf16"] for p in situ)
    assert all("_situv2_" in p["kernel"] for p in situ)
    gfx942 = one_stage.param_space(
        _fmoe_problem(quant=QuantType.per_1x128, arch="gfx942")
    )
    a16 = "_ZN5aiter60fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_16x128_flat_pf3E"
    bf16_only = "_ZN5aiter55fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_16x128_pf3E"
    listed = {(p["kernel"], p["block_m"], p["xbf16"], p["flat"]) for p in gfx942}
    assert {(a16, 1, False, 1), (a16, 1, True, 1), (bf16_only, 16, True, 0)} <= listed
    assert (bf16_only, 16, False, 0) not in listed
    fp4_in = _mx_problem(dtypes.fp4x2, dtypes.fp4x2, input_dtype=dtypes.fp4x2)
    assert {p["flat"] for p in one_stage.param_space(fp4_in)} == {0, post_reduce}
    for model_dim in (256, 2880):
        problem = _mx_problem(dtypes.fp4x2, dtypes.fp4x2)
        problem = dataclasses.replace(
            problem, shape=dataclasses.replace(problem.shape, model_dim=model_dim)
        )
        assert one_stage.param_space(problem) == ()
    monkeypatch.setattr(
        asm,
        "_fmoe_1stage_fits",
        lambda p, quant: (("a", 32, 256, 0), ("b", 16, 256, 1)),
    )
    for problem, expected in (
        (
            _mx_problem(
                dtypes.bf16, dtypes.fp4x2, ActivationType.Situv2, **_SITUV2_UNSHUFFLED
            ),
            {"b"},
        ),
        (_mx_problem(dtypes.fp4x2, dtypes.fp4x2), {"a", "b"}),
    ):
        assert {p["kernel"] for p in one_stage.param_space(problem)} == expected


def test_asm_1stage_per_1x32_candidates_run_as_tuned_rows(monkeypatch):
    from aiter.moev2.execute.metadata import AsmMoeMode
    from aiter.moev2.migration import a4w4, a16w4
    from aiter.moev2.segments import asm

    one_stage = asm.AsmFmoe1Stage()
    problems = (
        (_mx_problem(dtypes.fp4x2, dtypes.fp4x2), a4w4),
        (
            _mx_problem(
                dtypes.bf16,
                dtypes.fp4x2,
                ActivationType.Situv2,
                inter_dim=384,
                **_SITUV2_UNSHUFFLED,
            ),
            a16w4,
        ),
    )
    for p, path in problems:
        space = one_stage.param_space(p)
        assert space
        # A post-reduce row is declined to legacy, which runs it.
        for params in (c for c in space if c["flat"] != AsmMoeMode.POST_REDUCE):
            row = {
                **_ROW_1STAGE,
                "block_m": params["block_m"],
                "kernelName1": params["kernel"],
                "xbf16": int(params["xbf16"]),
                "flat": float(params["flat"]),
            }
            _patch_lookup(monkeypatch, lambda problem, row=row: row)
            res = resolver.resolve(p, path.SEGMENTS)
            assert res.plan.structure()[0][-1] == "asm.fmoe_1stage", params
            kw = res.metadata.stage1.keywords
            assert kw["kernelName"] == params["kernel"], params
            assert (kw["xbf16"], kw["flat"]) == (params["xbf16"], params["flat"])


def test_opus_param_space_lists_a8w4_on_gfx950_only():
    from aiter.moev2.segments import opus

    segments = (opus.OpusGemm1(), opus.OpusGemm1Layout(), opus.OpusGemm2())
    for p in (_a8w4(arch="gfx942"), _mx_problem(dtypes.fp4x2, dtypes.fp4x2)):
        assert all(s.param_space(p) == () for s in segments)


class _Listed(Segment):
    name = "test.listed"
    prefixes = (kernel_names.CK2STAGES,)

    def param_space(self, p):
        return (
            Params(kernel="a", block_m=32, nt=False),
            Params(kernel="a", block_m=64, nt=True),
            Params(kernel="b", block_m=32, nt=False),
        )


def test_params_reason_compares_the_candidate_fields():
    p = _tuning_problem()
    assert Segment().params_reason(p, Params(kernel="a")) == "no candidates"
    s = _Listed()
    for params, reason in (
        (Params(kernel="a", block_m=64, nt=True), None),
        (Params(kernel="b", block_m=32, nt=False, ksplit=0, kernel2="x"), None),
        (Params(kernel="c", block_m=32, nt=False), "not a candidate"),
        (Params(kernel="a", block_m=16, nt=True), "differs: block_m"),
        (Params(kernel="a", block_m=32, nt=True), "differs: block_m"),
        (Params(kernel="b", block_m=64, nt=True), "differs: block_m, nt"),
        (Params(kernel="b", block_m=32), "differs: nt"),
    ):
        assert s.params_reason(p, params) == reason, params
        assert s.params_valid(p, params) is (reason is None)


def test_param_reasons_reads_each_kernel_choice_over_the_plan_params():
    from aiter.moev2.dispatch import coverage

    class Unnamed(Segment):
        name = "test.unnamed"

    listed = _Listed()
    tuned_plan = plan.MoePlan(
        (
            plan.SegmentChoice(Unnamed(), Params(kernel="a")),
            plan.SegmentChoice(listed, Params(kernel="a", nt=False)),
            plan.SegmentChoice(listed, Params(kernel="b", block_m=64, nt=False)),
            plan.SegmentChoice(listed, Params()),
        ),
        "tuned",
        params=Params(block_m=32, ksplit=2),
    )
    assert coverage.param_reasons(_tuning_problem(), tuned_plan) == [
        (listed, None),
        (listed, "differs: block_m"),
    ]


def test_params_reason_compares_the_flydsl_layout_stage1_as_it_runs():
    from aiter.moev2.segments import mxfp4

    a4w4 = _mx_problem(dtypes.fp4x2, dtypes.fp4x2)
    layout1 = mxfp4.FlydslGemm1Layout()
    candidate = layout1.param_space(a4w4)[0]
    kernel2 = next(
        c["kernel"]
        for c in mxfp4.FlydslLayoutGemm2().param_space(a4w4)
        if c["block_m"] == candidate["block_m"]
    )
    plain = candidate.replace(kernel=candidate["kernel"].removesuffix("_fp4"))
    assert plain["kernel"] != candidate["kernel"]
    assert layout1.params_valid(a4w4, plain.replace(kernel2=kernel2))
    assert layout1.params_reason(a4w4, plain) == "not a candidate"
    other_m = 64 if candidate["block_m"] != 64 else 32
    wrong_m = plain.replace(kernel2=kernel2, block_m=other_m)
    assert layout1.params_reason(a4w4, wrong_m) == "differs: block_m"
    fp8_kernel2 = kernel2.replace("_afp4_", "_afp8_")
    assert fp8_kernel2 != kernel2
    assert layout1.params_reason(a4w4, candidate.replace(kernel2=fp8_kernel2)) == (
        "not a candidate"
    )
    unknown = candidate.replace(kernel="flydsl_moe1_unknown", kernel2=kernel2)
    assert layout1.params_reason(a4w4, unknown) == "not a candidate"


def test_shipped_tuned_rows_match_the_recorded_tuner_coverage():
    _subprocess_check("row_params_checks.py")
