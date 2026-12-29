# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""aiter.moev2.dispatch.coverage: gaps, tuned rows that do not run, segment reach.

NOTE: part of the aiter.moev2 migration (under active development, not graduated).
Please coordinate changes with the moev2 owners (@qli88). See aiter/moev2/README.md.

Golden snapshots: after an intended change to legacy MoE dispatch, run
`python tests/moe_dispatch/snapshot.py --update` and paste the changes it prints into
the PR.
"""

import pathlib
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import torch

from aiter import ActivationType, QuantType, dtypes
from aiter.moev2.dispatch import coverage
from aiter.moev2.dispatch.ranking import Entry, match
from aiter.moev2.problem import MoeProblem

_HERE = pathlib.Path(__file__).resolve().parent


def _problem(
    quant=QuantType.per_Tensor, w=dtypes.fp8, g1u1=True, token=64, hidden_pad=0, **kw
):
    args = (token, 7168, 256, 256, 8, dtypes.bf16, w, w, quant, g1u1)
    args += (ActivationType.Silu, False, hidden_pad, 0)
    return MoeProblem.from_legacy_key(*args, arch="gfx950", cu_num=256, **kw)


def test_the_coverage_report_passes_over_the_key_grid():
    proc = subprocess.run(
        [sys.executable, str(_HERE / "moe_dispatch" / "coverage_checks.py"), "--check"],
        cwd=_HERE.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout[-6000:] + proc.stderr[-3000:]


def test_classify_tells_plans_gaps_and_legacy_branches_apart():
    from aiter.moev2.migration import a8w8_pt, a16w16

    kind, resolution = coverage.classify(_problem(), a8w8_pt.SEGMENTS)
    assert kind == "plan" and resolution.plan is not None
    assert coverage.row_status(_problem(), resolution) is None
    # No a8w8_pt segment runs int8 per_1x32, and no ranking entry names a branch.
    kind, resolution = coverage.classify(
        _problem(QuantType.per_1x32, dtypes.i8), a8w8_pt.SEGMENTS
    )
    assert (kind, resolution.declined) == ("gap", "no feasible plan")
    # bf16 g1u0 on gfx950: no segment runs it; the ranking names legacy's CK branch.
    g1u0 = _problem(QuantType.No, dtypes.bf16, g1u1=False)
    assert coverage.classify(g1u0, a16w16.SEGMENTS)[0] == "legacy"
    # Unshuffled fp8 CK weights on gfx950: the resolver raises, as legacy does.
    unshuffled = _problem(is_shuffled=False)
    assert coverage.classify(unshuffled, a8w8_pt.SEGMENTS) == ("raises", None)
    assert coverage.row_status(unshuffled, None) is None


def test_takes_rejects_the_keys_claims_rejects():
    from aiter.moev2 import api
    from aiter.moev2.migration import a4w4, a8w8_pt, fhmoe

    takes = a8w8_pt.PATH.takes
    assert takes(_problem())
    assert not takes(_problem(has_stage1_bias=True))
    assert takes(_problem(hidden_pad=128))
    assert not takes(_problem(has_stage2_scatter=True))
    # Legacy reads the flag only on an MXMOE row and ignores a q_dtype_a2 here.
    assert takes(_problem(_exclude_mxmoe=True))
    assert takes(_problem(q_dtype_a2=dtypes.fp8))
    takes, fp4 = a4w4.PATH.takes, dtypes.fp4x2
    assert takes(_problem(QuantType.per_1x32, fp4, has_stage1_bias=True))
    assert takes(_problem(QuantType.per_1x32, fp4, _exclude_mxmoe=True))
    assert not takes(_problem(QuantType.per_1x32, fp4, has_stage2_scatter=True))
    takes, base = fhmoe.PATH.takes, api.fhmoe_problem(_problem(QuantType.per_1x32, fp4))
    assert takes(base)
    assert takes(replace(base, features=base.features | {"num_local_tokens"}))
    # Scales no kernel reads (an a2_scale, an a1_scale of bf16 activations), and the
    # routing weights in stage 1.
    for features in ({"act_scales"}, {"act_scales", "a1_scale"}, {"doweight_stage1"}):
        assert not takes(replace(base, features=base.features | features))


def _reach_errors(reach, *, ranked=False, used=None, tested=()):
    segment = SimpleNamespace(name="x.seg", reach=reach)
    table = (
        (Entry("x", match(quant_type=QuantType.per_1x128), otherwise=["x.seg"]),)
        if ranked
        else ()
    )
    return coverage.segment_errors(
        [SimpleNamespace(segments=[segment])], table=table, used=used, tested=tested
    )


def test_each_reach_is_checked():
    assert _reach_errors("ranked", ranked=True) == []
    assert "in no ranking entry" in _reach_errors("ranked")[0]
    assert _reach_errors("tuned", used={"x.seg"}) == []
    assert _reach_errors("tuned") == []  # usage not known: not checked
    assert "no shipped tuned row runs it" in _reach_errors("tuned", used=set())[0]
    assert "but in a ranking entry" in _reach_errors("tuned", ranked=True)[0]
    assert _reach_errors("hibernating", used=set(), tested={"x.seg"}) == []
    assert "a shipped tuned row runs it" in "".join(
        _reach_errors("hibernating", used={"x.seg"}, tested={"x.seg"})
    )
    assert "without a GPU test" in _reach_errors("hibernating", used=set())[0]
    assert "but in a ranking entry" in "".join(
        _reach_errors("hibernating", ranked=True, tested={"x.seg"})
    )
    assert "unknown reach" in _reach_errors("tuned_only")[0]


def test_the_registered_segments_hold_their_reach():
    sys.path.insert(0, str(_HERE))
    from moe_dispatch import hibernating

    from aiter.moev2 import paths

    registered = paths.registered().values()
    assert coverage.segment_errors(registered, tested=set(hibernating.TESTS)) == []
    ranked = coverage.ranked_segments()
    segments = {s.name: s for p in registered for s in p.segments}
    assert {"sort", "ck.gemm1", "flydsl_fhmoe.gemm2", "impl.whole_graph"} <= ranked
    assert {"mxmoe.gemm1_unsorted", "sort.flat"} <= {
        name for name, s in segments.items() if s.reach == "tuned"
    }


def test_every_hibernating_segment_lists_its_test():
    sys.path.insert(0, str(_HERE))
    from moe_dispatch import hibernating

    from aiter.moev2 import paths

    segments = {s for p in paths.registered().values() for s in p.segments}
    assert set(hibernating.TESTS) == {
        s.name for s in segments if s.reach == "hibernating"
    }


def test_known_unclaimed_lists_features_and_reasons_not_new_combinations():
    sys.path.insert(0, str(_HERE))
    from moe_dispatch import known_unclaimed as ku

    from aiter.moev2.migration import a8w8_pt

    names = [u.name for u in ku.KNOWN]
    assert len(set(names)) == len(names)
    for u in ku.KNOWN:
        assert u.why and u.triage in ("pending", "port", "legacy bug"), u.name
    plain = _problem()
    assert ku.family(plain) == "a8w8_pt" and ku.find(plain) is None
    bias = _problem(has_stage1_bias=True)
    assert ku.find(bias).name == "bias on a8w8_pt"
    # Only the families listed for a feature: the MXFP4 paths take bias.
    a4w4 = _problem(QuantType.per_1x32, dtypes.fp4x2, has_stage1_bias=True)
    assert ku.family(a4w4) == "a4w4" and ku.find(a4w4) is None
    relu2 = MoeProblem.from_legacy_key(
        64, 7168, 256, 256, 8, dtypes.bf16, dtypes.fp8, dtypes.fp8, QuantType.per_Tensor,
        False, ActivationType.Relu2, False, 0, 0, arch="gfx950", cu_num=256,
    )  # fmt: skip
    assert ku.find(relu2) is None and a8w8_pt.PATH.takes(relu2)
    assert not a8w8_pt.PATH.takes(replace(relu2, arch="gfx942"))
    # gfx1201: the CK formats are taken; int8 and per_1x32 kernels do not run there.
    gfx1201 = replace(plain, arch="gfx1201")
    assert ku.find(gfx1201) is None and a8w8_pt.PATH.takes(gfx1201)
    int8 = replace(_problem(w=dtypes.i8), arch="gfx1201")
    assert ku.find(int8).name == "int8 on gfx1201 (1b.2)"
    assert not a8w8_pt.PATH.takes(int8)
    mxfp4 = replace(_problem(QuantType.per_1x32, dtypes.fp4x2), arch="gfx1201")
    assert ku.find(mxfp4).name == "per_1x32 on gfx1201 (1b.2)"


def test_known_declines_match_path_reason_and_problem():
    sys.path.insert(0, str(_HERE))
    from moe_dispatch import known_declines

    from aiter.moev2 import paths

    registered = set(paths.registered())
    for known in known_declines.KNOWN:
        assert known.paths <= registered and known.why, known.name
        assert known.triage in ("pending", "port", "legacy bug"), known.name
    g1u0 = _problem(QuantType.No, dtypes.bf16, g1u1=False)
    reason = "ranking a16w16_g1u0[not fmoe_1stage]: CK 2-stage g1u0 is not ported"
    found = known_declines.find("a16w16", g1u0, reason)
    assert found is not None and "5.3" in found.name
    assert known_declines.find("a8w8_pt", g1u0, reason) is None
    assert (
        known_declines.find("a16w16", _problem(QuantType.No, dtypes.bf16), "x") is None
    )
    padding = "ranking a4w4[...]: CK 2-stage, padding ignored is not ported"
    assert known_declines.find("a4w4", _problem(), padding) is None
    # A g1u0 key declined for another reason is not a g1u0 decline.
    assert known_declines.find("a16w16", g1u0, "x") is None
    assert known_declines.find("a16w16", g1u0, "no feasible plan") is not None
    one_stage = MoeProblem.from_legacy_key(
        64, 7168, 256, 256, 8, dtypes.bf16, dtypes.bf16, dtypes.bf16, QuantType.No,
        False, ActivationType.Silu, False, 0, 0, arch="gfx942", cu_num=304,
    )  # fmt: skip
    assert known_declines.find("a16w16", one_stage, "no feasible plan") is None
    # A bf16 clamp no kernel applies on gfx1201 (no FlyDSL kernel runs there).
    plain = _problem(QuantType.No, dtypes.bf16)
    activation = replace(plain.activation, swiglu_limit=3.0)
    clamped = replace(plain, activation=activation, arch="gfx1201")
    found = known_declines.find("a16w16", clamped, "no feasible plan")
    assert found is not None and "gfx1201" in found.name
    for other in (replace(clamped, arch="gfx950"), replace(plain, arch="gfx1201")):
        assert known_declines.find("a16w16", other, "no feasible plan") is None
    situv2_ck = (
        "ranking a4w4_situv2[not mxmoe_fallback, not flydsl_mxfp4]: CK-Tile split-K "
        "MXFP4 or CK 2-stage SiTUv2 is not ported"
    )
    for reason in (situv2_ck, f"the lookup after the sort declines ({situv2_ck})"):
        found = known_declines.find("a4w4", _problem(), reason)
        assert found is not None and "SiTUv2 on CK-Tile" in found.name
    assert known_declines.find("a4w4", _problem(), f"{situv2_ck} (x)") is None


def test_known_declines_name_the_row_families():
    sys.path.insert(0, str(_HERE))
    from moe_dispatch import known_declines

    padded = MoeProblem.from_legacy_key(
        64, 7168, 256, 256, 8, dtypes.bf16, dtypes.fp4x2, dtypes.fp4x2,
        QuantType.per_1x32, True, ActivationType.Silu, False, 128, 0,
        arch="gfx950", cu_num=256,
    )  # fmt: skip
    layout = (
        "no segments run kernelName1=flydsl_moe1_x, kernelName2=flydsl_moe2_layout_y"
    )
    assert known_declines.find("a4w4", padded, layout) is not None
    mxmoe = "no segments run kernelName1=flydsl_mxmoe_g1_x, kernelName2=flydsl_moe2_y"
    assert known_declines.find("a4w4", padded, mxmoe) is not None
    plain = "no segments run kernelName1=flydsl_moe1_x, kernelName2=flydsl_moe2_y"
    assert known_declines.find("a4w4", padded, plain) is None


def test_known_call_gaps_classify_every_input_of_the_decision():
    sys.path.insert(0, str(_HERE))
    from moe_dispatch import known_call_gaps as kc

    from aiter.moev2 import paths
    from aiter.moev2.dispatch import call_cache

    names = [g.name for g in kc.GAPS]
    assert len(set(names)) == len(names)
    for gap in kc.GAPS:
        assert gap.why and gap.todo, gap.name
        assert gap.triage in ("pending", "port", "legacy bug"), gap.name
    params = set()
    for entry in call_cache.ENTRY_FUNCTIONS:
        params |= set(call_cache.entry_params(entry))
    missing = sorted(params - set(kc.PARAMS))
    assert not missing, f"classify {missing} in known_call_gaps.PARAMS"
    assert set(kc.PARAMS) == params
    assert set(kc.STATE) == set(call_cache.STATE)
    assert set(kc.ENTRIES) == set(paths.ENTRIES)
    for name, kind in call_cache.PARAMS.items():
        if kind == call_cache.EXEC:
            assert kc.PARAMS[name] == kc.TAKEN, name
    referenced = set()
    for table in (kc.PARAMS, kc.STATE, kc.ENTRIES):
        for name, value in table.items():
            if value in (kc.KEY, kc.TAKEN):
                continue
            assert value and all(kc.find(g) is not None for g in value), name
            referenced |= set(value)
    assert referenced == set(names)


def _op_call(quant=QuantType.No, w=dtypes.bf16, g1u1=True, **changes):
    """A `fused_moe_` call of CPU tensors, by parameter name."""
    import inspect

    from aiter.fused_moe import fused_moe_
    from aiter.ops.flydsl.moe_common import GateMode

    tokens, model_dim, inter_dim, experts, topk = 64, 256, 128, 8, 2
    packed = 2 if w == dtypes.fp4x2 else 1
    w1 = torch.empty(experts, (1 + g1u1) * inter_dim, model_dim // packed, dtype=w)
    w2 = torch.empty(experts, model_dim, inter_dim // packed, dtype=w)
    w1.is_shuffled = w2.is_shuffled = True
    call = {
        name: param.default
        for name, param in inspect.signature(fused_moe_).parameters.items()
        if param.default is not inspect.Parameter.empty
    }
    call.update(
        hidden_states=torch.empty(tokens, model_dim, dtype=dtypes.bf16),
        w1=w1,
        w2=w2,
        topk_weight=torch.empty(tokens, topk),
        topk_ids=torch.zeros(tokens, topk, dtype=torch.int32),
        w1_scale=None if quant == QuantType.No else torch.empty(1),
        w2_scale=None if quant == QuantType.No else torch.empty(1),
        activation=ActivationType.Silu.value,
        quant_type=quant.value,
        gate_mode=GateMode.SEPARATED.value,
    )
    call.update(changes)
    return call


def _gap_probes(kc):
    """`{gap: (base, probe)}`, each `(arch, call, presort registered)`: a path takes
    the base, and none the probe, which differs in what the gap is about alone."""
    fp4 = {"quant": QuantType.per_1x32, "w": dtypes.fp4x2}
    scales = {"w1_global_scale": torch.empty(8, 2), "w2_global_scale": torch.empty(8)}
    plain = ("gfx950", _op_call(), False)
    return {
        kc.DETERMINISTIC: (
            ("gfx942", _op_call(), False),
            ("gfx942", _op_call(deterministic=True), False),
        ),
        kc.PRESORT: (plain, ("gfx950", _op_call(), True)),
        kc.NVFP4: (
            ("gfx950", _op_call(**fp4), False),
            ("gfx950", _op_call(**fp4, **scales), False),
        ),
        kc.ACT_DTYPE: (plain, ("gfx950", _op_call(quant_dtype_a=dtypes.bf16), False)),
        kc.SITU_PARAMS: (
            plain,
            ("gfx950", _op_call(beta=1.0, linear_beta=1.0), False),
        ),
        kc.GFX1250: (
            ("gfx950", _op_call(g1u1=False), False),
            ("gfx1250", _op_call(g1u1=False), False),
        ),
    }


def test_no_path_takes_the_probe_of_a_known_call_gap(monkeypatch):
    sys.path.insert(0, str(_HERE))
    from moe_dispatch import arch_sim
    from moe_dispatch import known_call_gaps as kc

    from aiter.moev2 import envs, paths
    from aiter.moev2.dispatch import call_cache, tuned
    from aiter.presorted_moe import pop_presorted_moe, register_presorted_moe

    def route(arch, call, presort):
        with arch_sim.simulated_arch(arch):
            tuned.clear_cache()
            if presort:
                register_presorted_moe(object())
            try:
                return paths.route_to_v2(dict(call), "op")
            finally:
                if presort:
                    pop_presorted_moe()

    monkeypatch.setenv(envs.AITER_MOEV2, "on")
    monkeypatch.setenv(call_cache.AITER_MOEV2_CALL_CACHE, "check")
    for name in ("AITER_ONLINE_TUNE", "AITER_MOE_EXPLAIN", "AITER_USE_GROUPED_GEMM"):
        monkeypatch.delenv(name, raising=False)
    probes = _gap_probes(kc)
    # Their calls need gfx1250's grouped kernels, a runtime or an instance.
    unprobed = {kc.SCATTER_GFX1250, kc.COMM_FUSED, kc.MEGA_GFX1250}
    try:
        assert set(probes) | unprobed == {g.name for g in kc.GAPS}
        assert not set(probes) & unprobed
        for name, (base, probe) in probes.items():
            assert route(*base) is not None, name
            assert route(*probe) is None, f"{name}: a path takes it; remove the entry"
    finally:
        monkeypatch.undo()
        tuned.clear_cache()
