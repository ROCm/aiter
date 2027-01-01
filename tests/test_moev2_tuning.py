# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""aiter.moev2 tuning on the CPU: candidates per structure, `resolver.build`, the
measuring pieces, the search over a fake measure, the plan file and the CLI.

`build` against dispatch over the shipped tuned rows runs in a subprocess
(tests/moe_dispatch/build_checks.py); the rest are unit tests.
"""

import dataclasses
import itertools
import math
import pathlib
import subprocess
import sys
from collections import defaultdict

import pytest

from aiter import ActivationType, QuantType, dtypes
from aiter.moev2.dispatch import convert, resolver
from aiter.moev2.problem import MoeProblem, ParallelSpec, ScaleSpec, TailSpec
from aiter.moev2.segments.base import Params
from aiter.moev2.tuning import candidates as tc

_HERE = pathlib.Path(__file__).resolve().parent
_REPO = _HERE.parent
sys.path.insert(0, str(_HERE))


@pytest.fixture(autouse=True)
def _gfx950():
    from moe_dispatch import arch_sim

    with arch_sim.simulated_arch("gfx950"):
        yield


def _mx(q_a, activation=ActivationType.Silu, **kwargs):
    args = (64, 7168, 256, 256, 8, dtypes.bf16, q_a, dtypes.fp4x2, QuantType.per_1x32)
    args += (True, activation, False, 0, 0)
    kwargs.setdefault("is_shuffled", True)
    return MoeProblem.from_legacy_key(*args, **kwargs, arch="gfx950", cu_num=256)


def _a4w4_structures(filters=tc.NO_FILTERS):
    from aiter.moev2.migration import a4w4

    found, skipped = tc.structures(_mx(dtypes.fp4x2), a4w4.SEGMENTS, filters)
    return {s.name.replace("sort | quant.a1 | ", ""): s for s in found}, skipped


def test_build_runs_what_dispatch_runs_for_every_shipped_row():
    proc = subprocess.run(
        [sys.executable, str(_HERE / "moe_dispatch" / "build_checks.py"), "--check"],
        cwd=_REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout[-6000:] + proc.stderr[-3000:]


def test_structures_list_every_feasible_structure_with_candidates():
    from aiter.moev2.migration import a4w4

    p = _mx(dtypes.fp4x2)
    found, skipped = tc.structures(p, a4w4.SEGMENTS)
    plans, _ = resolver.feasible_plans(p, a4w4.SEGMENTS)
    assert {s.name for s in found} | skipped.keys() == {
        " | ".join(x.name for x in plan) for plan in plans
    }
    assert set(skipped.values()) == {
        "cktile.gemm1: no candidates",
        "cktile.gemm2: no candidates",
    }
    for s in found:
        tunables = [x for x in s.structure if resolver.tunable(x)]
        assert list(s.candidates) == [x.name for x in tunables]
        for x in tunables:
            assert s.candidates[x.name] == x.param_space(p)


def test_filters_keep_segments_families_and_kernel_names():
    ck = tc.Filters(only=frozenset({"ck"}))
    found, skipped = _a4w4_structures(ck)
    assert list(found) == ["ck.gemm1 | quant.inter | ck.gemm2"]
    assert skipped["sort | quant.a1 | ck.gemm1 | quant.inter | flydsl.gemm2"] == (
        "flydsl.gemm2: filtered out"
    )
    named = tc.Filters(only=frozenset({"flydsl.gemm1_q", "flydsl.gemm2"}))
    assert list(_a4w4_structures(named)[0]) == ["flydsl.gemm1_q | flydsl.gemm2"]
    # As legacy's, the exclude list filters the 2-stage ASM stage 1 and CK stage 2 only.
    found, skipped = _a4w4_structures(tc.Filters(exclude=("_",)))
    assert skipped["sort | quant.a1 | ck.gemm1 | quant.inter | ck.gemm2"] == (
        "ck.gemm2: filtered out"
    )
    assert found["flydsl.gemm1_q | flydsl.gemm2"] == (
        _a4w4_structures()[0]["flydsl.gemm1_q | flydsl.gemm2"]
    )
    # As legacy's, the regex applies to every stage's names.
    regex = tc.Filters(regex=r"^flydsl_moe1_|_t32x\d+x256_reduce$")
    found, _ = _a4w4_structures(regex)
    name = "flydsl.gemm1 | quant.inter | flydsl.gemm2"
    kernels = [c.kernel for c in found[name].candidates["flydsl.gemm2"]]
    assert kernels and all(k.endswith("_reduce") and "_t32x" in k for k in kernels)
    stage1 = _a4w4_structures()[0][name].candidates["flydsl.gemm1"]
    assert found[name].candidates["flydsl.gemm1"] == stage1
    assert "ck.gemm1 | quant.inter | ck.gemm2" not in found


def test_filters_from_the_legacy_tuner_env():
    env = {
        "TUNE_ONLY": "cktile,opus",
        "AITER_FMOE_TUNE_EXCLUDE_KERNELS": " _bnt2, ,_kw4",
        "TUNE_MOE_KERNEL_REGEX": "t32",
    }
    filters = tc.Filters.from_env(env)
    assert filters.only == frozenset(
        tc.TUNE_ONLY_SEGMENTS["cktile"] + tc.TUNE_ONLY_SEGMENTS["opus"]
    )
    assert filters.exclude == ("_bnt2", "_kw4")
    assert filters.regex == "t32"
    assert tc.Filters.from_env({}) == tc.NO_FILTERS
    assert tc.Filters.from_env({"TUNE_ONLY": ""}) == tc.NO_FILTERS
    opus = frozenset(tc.TUNE_ONLY_SEGMENTS["opus"])
    assert tc.Filters.from_env({"OPUS_ONLY": "1"}).only == opus
    assert tc.Filters.from_env({"OPUS_ONLY": "1", "TUNE_ONLY": "asm"}).only == (
        frozenset(tc.TUNE_ONLY_SEGMENTS["asm"])
    )
    skip = tc.Filters.from_env({"OPUS_SKIP_CKTILE": "1"})
    assert skip.drop == frozenset(tc.TUNE_ONLY_SEGMENTS["cktile"])
    assert "ck.gemm1 | quant.inter | ck.gemm2" not in _a4w4_structures(skip)[0]
    with pytest.raises(ValueError, match="TUNE_ONLY='flydslv3'"):
        tc.Filters.from_env({"TUNE_ONLY": "flydslv3"})


def test_tune_only_asm_tunes_the_ck_stage_2_after_an_asm_stage_1():
    from moe_dispatch import arch_sim

    from aiter.moev2.migration import a8w8_pt

    args = (64, 7168, 256, 256, 8, dtypes.bf16, dtypes.i8, dtypes.i8)
    args += (QuantType.per_Tensor, True, ActivationType.Silu, False, 0, 0)
    asm = tc.Filters.from_env({"TUNE_ONLY": "asm"})
    with arch_sim.simulated_arch("gfx942"):
        p = MoeProblem.from_legacy_key(
            *args, is_shuffled=True, arch="gfx942", cu_num=304
        )
        found, skipped = tc.structures(p, a8w8_pt.SEGMENTS, asm)
        every = {s.name: s for s in tc.structures(p, a8w8_pt.SEGMENTS)[0]}
    name = "sort | quant.a1 | asm.stage1 | quant.inter | ck.gemm2"
    assert [s.name for s in found] == [name]
    assert found[0].candidates == every[name].candidates
    assert skipped == {
        "sort | quant.a1 | ck.gemm1 | quant.inter | ck.gemm2": "ck.gemm1: filtered out"
    }


def test_combinations_agree_on_block_m_and_nt():
    a = (Params(block_m=32, nt=False), Params(block_m=64, nt=True), Params(block_m=128))
    b = (Params(block_m=32, nt=True), Params(block_m=32), Params(block_m=64))
    s = tc.StructureCandidates((), {"a": a, "b": b, "c": (Params(kernel="any"),)})
    assert s.block_ms() == (32, 64)
    combos = [(c["a"], c["b"]) for c in s.combinations()]
    assert combos == [(a[0], b[1]), (a[1], b[2])]
    assert [c["c"] for c in s.combinations()] == [Params(kernel="any")] * 2
    assert [(c["a"], c["b"]) for c in s.combinations(64)] == [(a[1], b[2])]


def test_candidate_row_holds_the_columns_dispatch_reads():
    found, _ = _a4w4_structures()
    s = found["ck.gemm1 | quant.inter | flydsl.gemm2"]
    combo = next(s.combinations(64))
    row = resolver.candidate_row(s.structure, combo)
    assert row == {
        "kernelName1": combo["ck.gemm1"].kernel,
        "kernelName2": combo["flydsl.gemm2"].kernel,
        "block_m": 64,
        "ksplit": 0,
        "nt": int(combo["ck.gemm1"].nt),
        "run_1stage": 0,
        "xbf16": 0,
        "flat": 0,
    }
    s = found["sort.flat | asm.fmoe_1stage"]
    combo = next(s.combinations())
    row = resolver.candidate_row(s.structure, combo)
    assert (row["kernelName2"], row["run_1stage"], row["flat"]) == ("", 1, 1)
    with pytest.raises(ValueError, match=r"missing for \['flydsl.gemm2'\]"):
        resolver.candidate_row(
            found["ck.gemm1 | quant.inter | flydsl.gemm2"].structure,
            {"ck.gemm1": combo["asm.fmoe_1stage"]},
        )
    with pytest.raises(ValueError, match=r"not tunable: \['sort'\]"):
        resolver.candidate_row(s.structure, {**combo, "sort": Params()})
    with pytest.raises(ValueError, match="disagree on block_m"):
        resolver.candidate_row(
            found["ck.gemm1 | quant.inter | flydsl.gemm2"].structure,
            {
                "ck.gemm1": Params(kernel="a", block_m=32),
                "flydsl.gemm2": Params(kernel="b", block_m=64),
            },
        )
    with pytest.raises(ValueError, match=r"no tuned-row column: \['tile'\]"):
        resolver.candidate_row(
            s.structure, {"asm.fmoe_1stage": Params(kernel="a", block_m=32, tile=1)}
        )


def test_build_declines_what_dispatch_declines():
    from aiter.moev2.migration import a8w4

    found, _ = _a4w4_structures()
    s = found["ck.gemm1 | quant.inter | ck.gemm2"]
    res = resolver.build(_mx(dtypes.fp4x2), s.structure, next(s.combinations()))
    assert res.plan is None
    assert res.declined == "tuned CK row for shuffled MXFP4 weights"
    s = found["flydsl.gemm1 | quant.inter | flydsl.gemm2"]
    combo = next(s.combinations())
    res = resolver.build(_mx(dtypes.fp4x2), s.structure, combo)
    assert res.plan is not None and res.plan.source == "tuned"
    assert res.metadata.stage1.keywords["kernelName"] == combo["flydsl.gemm1"].kernel
    stage2 = combo["flydsl.gemm2"]
    other = {**combo, "flydsl.gemm2": stage2.replace(kernel=stage2.kernel + "_x")}
    res = resolver.build(_mx(dtypes.fp4x2), s.structure, other)
    assert res.declined == "flydsl.gemm2 runs no candidate: not a candidate"
    # Only the fused-quant stage 1 writes the v2 intermediate some Opus GEMM2s read
    # (FlyDSL's fp8 stage 1 reads interleaved gate/up only).
    p = _mx(dtypes.fp8, gate_mode="interleave", gate_up_interleave=True)
    found, _ = tc.structures(p, a8w4.SEGMENTS)
    (s,) = [
        s for s in found if s.name.endswith("flydsl.gemm1 | quant.inter | opus.gemm2")
    ]
    reasons = {resolver.build(p, s.structure, c).declined for c in s.combinations(32)}
    assert None in reasons
    assert any(
        r and r.startswith("the chosen kernels disagree: opus.gemm2 reads")
        for r in reasons
    )


def test_build_declines_a_row_dispatch_discards(monkeypatch):
    from aiter.moev2.segments import mxfp4
    from aiter.moev2.segments.base import RowRejection

    found, _ = _a4w4_structures()
    s = found["flydsl.gemm1 | quant.inter | flydsl.gemm2"]
    warning = "[fused_moe] discarding FlyDSL tuned config; using default heuristics"
    monkeypatch.setattr(
        mxfp4.FlydslGemm2, "check_row", lambda *_, **__: RowRejection(warning)
    )
    res = resolver.build(_mx(dtypes.fp4x2), s.structure, next(s.combinations()))
    assert res.declined == f"discarded: {warning}", res


def test_build_declines_a_1stage_kernel_on_the_other_sort():
    # `param_space` lists the FLAT and non-FLAT kernels on both sorts; dispatch puts
    # a row on the sort matching its `flat`.
    from aiter.moev2.migration import a8w8_blockscale

    args = (1, 6144, 256, 257, 9, dtypes.bf16, dtypes.fp8, dtypes.fp8)
    args += (QuantType.per_1x128, True, ActivationType.Silu, False, 0, 0)
    p = MoeProblem.from_legacy_key(*args, arch="gfx950", cu_num=256)
    found, _ = tc.structures(p, a8w8_blockscale.SEGMENTS)
    one_stage = [s for s in found if list(s.candidates) == ["asm.fmoe_1stage"]]
    assert {s.structure[0].name for s in one_stage} == {"sort", "sort.flat"}
    for s in one_stage:
        flat = s.structure[0].name == "sort.flat"
        flats = set()
        for combo in s.combinations():
            res = resolver.build(p, s.structure, combo)
            flats.add(bool(combo["asm.fmoe_1stage"]["flat"]))
            if bool(combo["asm.fmoe_1stage"]["flat"]) == flat:
                assert res.plan is not None, res.declined
            else:
                assert res.declined.startswith("no segment runs 1-stage "), res
        assert flats == {False, True}


def test_build_carries_nt_and_ksplit_to_the_launches(monkeypatch):
    from aiter.moev2.migration import a8w8_blockscale

    # The env overrides of tuned rows do not apply to a built row.
    monkeypatch.setenv("AITER_BYPASS_TUNE_CONFIG", "1")
    monkeypatch.setenv("AITER_USE_NT", "0")
    monkeypatch.setenv("AITER_KSPLIT", "-1")
    args = (64, 7168, 256, 256, 8, dtypes.bf16, dtypes.fp8, dtypes.fp8)
    args += (QuantType.per_1x128, True, ActivationType.Silu, False, 0, 0)
    p = MoeProblem.from_legacy_key(*args, arch="gfx950", cu_num=256)
    found, _ = tc.structures(p, a8w8_blockscale.SEGMENTS)
    (s,) = [s for s in found if list(s.candidates) == ["ck.gemm1", "ck.gemm2"]]
    for nt, ksplit in ((False, 0), (False, 2), (True, 0), (True, 2)):
        combo = next(
            c
            for c in s.combinations()
            if c["ck.gemm1"]["nt"] is nt and c["ck.gemm1"]["ksplit"] == ksplit
        )
        res = resolver.build(p, s.structure, combo)
        stage1, stage2 = res.metadata.stage1.keywords, res.metadata.stage2.keywords
        assert stage1["use_non_temporal_load"] is stage2["use_non_temporal_load"] is nt
        assert stage1["splitk"] == res.metadata.ksplit == ksplit
        assert res.plan.params["ksplit"] == ksplit


def test_build_declines_the_layout_stages_of_an_fp8_gemm2_input():
    # Todo 2.34: dispatch runs the fp8 twins of the key's fp4 layout names.
    from aiter.moev2.migration import a4w4

    p = _mx(dtypes.fp4x2, q_dtype_a2=dtypes.fp8)
    found, _ = tc.structures(p, a4w4.SEGMENTS)
    for s in found:
        combos = itertools.islice(s.combinations(), 50)
        built = [resolver.build(p, s.structure, c) for c in combos]
        if "flydsl.gemm1_layout" in s.candidates:
            # The fp8 twin of an `_ldspa` GEMM2 is no kernel: dispatch raises.
            assert all(
                res.declined == "flydsl.gemm1_layout runs no candidate: not a candidate"
                or res.declined.startswith("dispatch raises: ")
                for res in built
            ), {res.declined for res in built}
        elif "ck.gemm2" not in s.candidates or "ck.gemm1" not in s.candidates:
            assert any(res.plan is not None for res in built), s.name


def test_build_resolves_a_gfx942_flydsl_config():
    """The tuner sees the gfx942 FlyDSL pipelines' stages: each pair of a stage-1 and
    a stage-2 candidate builds as the plan of its config, and a pair that is no config
    (another block_m, or no backend config) is refused."""
    from aiter.moev2.migration import a16w16
    from aiter.moev2.segments.flydsl_gfx942 import config_of

    args = (16, 2048, 256, 64, 8, dtypes.bf16, dtypes.bf16, dtypes.bf16, QuantType.No)
    p = MoeProblem.from_legacy_key(
        *args, True, ActivationType.Silu, False, 0, 0, arch="gfx950", cu_num=256
    )
    found, _ = tc.structures(p, a16w16.SEGMENTS)
    prefill = "flydsl942.sort | flydsl942.gemm1 | flydsl942.gemm2 | flydsl942.reduce"
    decode = "flydsl942.sort_decode | flydsl942.gemm1_decode | flydsl942.gemm2_decode"
    built = set()
    for s in found:
        if s.name not in (prefill, decode):
            continue
        for combo in s.combinations():
            k1 = combo[s.structure[1].name].kernel
            k2 = combo[s.structure[2].name].kernel
            try:
                config = config_of(k1, k2)
            except ValueError:
                config = None
            if combo[s.structure[1].name].block_m != combo[s.structure[2].name].block_m:
                config = None
            res = resolver.build(p, s.structure, combo)
            if config is None:
                assert res.plan is None
                continue
            assert res.plan is not None, (s.name, combo, res.declined)
            assert res.metadata.stage1.keywords["kernelName"] == k1
            assert res.metadata.stage2.keywords["kernelName"] == k2
            assert res.metadata.full_impl is None
            built.add(config)
    assert "64_128_128_True:default:0" in built and "16_16_16_False:default:0" in built
    # A stage 1 and a stage 2 of two configs.
    s = next(s for s in found if s.name == prefill)
    gemm1 = s.structure[1].name
    combo = next(s.combinations())
    mixed = {**combo, gemm1: combo[gemm1].replace(kernel=combo[gemm1].kernel + "_nt")}
    assert resolver.build(p, s.structure, mixed).plan is None


def test_build_resolves_a_gfx942_fp8_blockscale_config():
    """The tuner sees the gfx942 FP8 block-scale pipeline's stages: GateUp's one
    candidate with each of Down's two output modes builds as the plan of that config,
    the one legacy's e2e tune times; a pair that is no config is refused."""
    from moe_dispatch import arch_sim

    from aiter.moev2.migration import a8w8_blockscale
    from aiter.moev2.segments import flydsl_gfx942_blockscale as blockscale

    with arch_sim.simulated_arch("gfx942_cu80") as (gfx, cu_num):
        args = (256, 7168, 2048, 33, 10, dtypes.bf16, dtypes.fp8, dtypes.fp8)
        p = MoeProblem.from_legacy_key(
            *args,
            QuantType.per_1x128,
            True,
            ActivationType.Silu,
            False,
            0,
            0,
            is_shuffled=True,
            arch=gfx,
            cu_num=cu_num,
        )
        found, _ = tc.structures(p, a8w8_blockscale.SEGMENTS)
        name = "flydsl942bs.sort | flydsl942bs.gemm1 | flydsl942bs.gemm2"
        (s,) = [s for s in found if s.name == name]
        built = set()
        for combo in s.combinations():
            k1 = combo["flydsl942bs.gemm1"].kernel
            k2 = combo["flydsl942bs.gemm2"].kernel
            res = resolver.build(p, s.structure, combo)
            assert res.plan is not None, (combo, res.declined)
            assert res.metadata.stage1.keywords["kernelName"] == k1
            assert res.metadata.stage2.keywords["kernelName"] == k2
            assert res.metadata.block_m == 256
            built.add(blockscale.config_of(k1, k2))
        assert built == {"atomic", "single_store"}
        combo = next(s.combinations())
        gemm2 = combo["flydsl942bs.gemm2"]
        mixed = {
            **combo,
            "flydsl942bs.gemm2": gemm2.replace(kernel=gemm2.kernel + "_x"),
        }
        assert resolver.build(p, s.structure, mixed).plan is None


def test_check_output_passes_on_the_error_ratio_or_the_cosine_distance():
    import torch

    from aiter.moev2.tuning import measure as tm

    ref = torch.linspace(1.0, 2.0, 1000)
    assert tm.check_output(ref.clone(), ref) is None
    off = ref.clone()
    off[:50] += 1.0  # 5% of the elements wrong, cosine distance above 0.01
    assert tm.errors(off, ref)[1] > tm.COS_TOL
    assert tm.check_output(off, ref) is None
    scaled = ref * 1.05  # every element wrong, cosine distance about 1.2e-3
    assert tm.errors(scaled, ref)[0] == 1.0
    assert tm.check_output(scaled, ref) is None
    assert tm.check_output(-ref, ref).startswith("mismatch: error ratio 1 > 0.1")
    nan = ref.clone()
    nan[3] = float("nan")
    assert tm.check_output(nan, ref) == "non-finite output"
    assert tm.check_output(ref, nan) == "non-finite reference"
    assert tm.check_output(torch.zeros_like(ref), ref) == "all-zero output"
    assert tm.check_output(torch.zeros(4), torch.zeros(4)) is None


def test_stats_reports_the_median_and_the_spread():
    from aiter.moev2.tuning import measure as tm

    t = tm.stats([10.0, 12.0, 8.0, 30.0], "graph")
    assert (t.median_us, t.samples, t.mode) == (11.0, 4, "graph")
    assert t.cov == pytest.approx(77**0.5 / 15)
    assert tm.stats([5.0], "eager").cov == 0.0


def test_rotating_copies_exceed_the_cache_and_share_weights_that_do_not_fit():
    import torch

    from aiter.moev2.tuning import measure as tm

    w1 = torch.zeros(64 << 20, dtype=torch.uint8)
    w1.is_shuffled = True
    x = torch.zeros(64 << 10, dtype=torch.uint8)
    call = {"hidden_states": x, "w1": w1, "w2": w1, "topk": 8}
    assert tm.copy_count(call, free_bytes=1 << 34) == (4, True)
    assert tm.copy_count(call, free_bytes=1 << 23) == (tm.MAX_COPIES, False)
    # The copies sharing the weights fit in half of the free memory too.
    assert tm.copy_count(call, free_bytes=1 << 20) == (9, False)
    assert tm.copy_count(call, free_bytes=0) == (1, False)
    big = {
        "hidden_states": torch.empty(16384, 4096, dtype=torch.bfloat16, device="meta"),
        "w1": torch.empty(32 << 20, dtype=torch.uint8, device="meta"),
    }
    assert tm.copy_count(big, free_bytes=64 << 20) == (1, False)
    calls = tm.rotations(call, 3, with_weights=False)
    assert calls[0] is call and len(calls) == 3
    assert all(c["w1"] is w1 and c["topk"] == 8 for c in calls)
    assert len({c["hidden_states"].data_ptr() for c in calls}) == 3
    copied = tm.rotations(call, 2, with_weights=True)[1]["w1"]
    assert copied.data_ptr() != w1.data_ptr() and copied.is_shuffled


def test_problems_and_params_pickle_into_another_process():
    import pickle

    from aiter.moev2.problem import FrozenMap

    p = Params(kernel="k", block_m=32)
    q = pickle.loads(pickle.dumps(p))
    assert type(q) is Params and q == p and q.kernel == "k"
    m = FrozenMap({"a": "x"})
    object.__setattr__(m, "_hash", 0)  # as hashed by a process with another seed
    assert hash(pickle.loads(pickle.dumps(m))) == hash(FrozenMap({"a": "x"}))
    problem = _mx(dtypes.fp4x2)
    assert pickle.loads(pickle.dumps(problem)) == problem


def test_a_task_measures_the_plan_it_names():
    from aiter.moev2.tuning import task as tt

    found, _ = _a4w4_structures()
    s = found["flydsl.gemm1 | quant.inter | flydsl.gemm2"]
    combo = next(s.combinations())
    names = tuple(x.name for x in s.structure)
    p = _mx(dtypes.fp4x2)
    res = tt.resolution(tt.Task(p, "a4w4", names, tuple(combo.items())))
    assert res.plan == resolver.build(p, s.structure, combo).plan
    assert res.plan.source == "tuned"
    resolved = tt.resolution(tt.Task(p, "a4w4"))
    assert resolved.plan == resolver.resolve(p, _path_segments("a4w4")).plan
    res = tt.resolution(tt.Task(p, "a4w4", ("sort", "nothing"), ()))
    assert res.plan is None and res.declined.startswith("no feasible structure")


def _path_segments(name):
    from aiter.moev2 import paths

    return paths.registered()[name].segments


def _toy(payload):
    import os
    import time

    from aiter.moev2.tuning.pool import Restart

    kind, value = payload
    if kind == "crash":
        os._exit(7)
    if kind == "hang":
        time.sleep(60)
    if kind == "raise":
        raise ValueError(value)
    if kind == "restart":
        raise Restart(value)
    return value, os.environ.get("HIP_VISIBLE_DEVICES"), os.getpid()


def test_the_pool_survives_crashes_hangs_and_restarts():
    from aiter.moev2.tuning.pool import Failed, Pool

    payloads = [("ok", 0), ("crash", 1), ("ok", 2), ("hang", 3), ("raise", "bad")]
    payloads += [("restart", 5), ("ok", 6), ("ok", 7)]
    with Pool(_toy, devices=("3", "4"), timeout=3) as pool:
        results = list(pool.map(payloads))
    out = dict(results)
    assert sorted(i for i, _ in results) == list(range(len(payloads)))
    assert out[1] == Failed("worker died (exit code 7)")
    assert out[3] == Failed("timed out after 3 s")
    assert out[4] == Failed("ValueError: bad")
    assert out[5] == 5
    ok = [out[i] for i in (0, 2, 6, 7)]
    assert [v for v, _, _ in ok] == [0, 2, 6, 7]
    assert {device for _, device, _ in ok} <= {"3", "4"}


def test_pool_workers_start_with_their_device(monkeypatch):
    import multiprocessing.context
    import os

    from aiter.moev2.tuning.pool import Pool

    started = []
    start = multiprocessing.context.SpawnProcess.start

    def recording(process):
        started.append(os.environ.get("HIP_VISIBLE_DEVICES"))
        start(process)

    monkeypatch.setattr(multiprocessing.context.SpawnProcess, "start", recording)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0,1,2,3")
    with Pool(_toy, devices=("3", "4", None), timeout=60):
        assert started == ["3", "4", "0,1,2,3"]
        assert os.environ["HIP_VISIBLE_DEVICES"] == "0,1,2,3"
    monkeypatch.delenv("HIP_VISIBLE_DEVICES")
    with Pool(_toy, devices=("5",), timeout=60):
        assert started[-1] == "5" and "HIP_VISIBLE_DEVICES" not in os.environ


def test_workers_started_from_several_threads_keep_their_device(monkeypatch):
    import multiprocessing.context
    import os
    import threading
    import time

    from aiter.moev2.tuning.pool import start_spawned

    started = []

    def slow_start(process):
        time.sleep(0.05)
        started.append((process._args[0], os.environ.get("HIP_VISIBLE_DEVICES")))

    monkeypatch.setattr(multiprocessing.context.SpawnProcess, "start", slow_start)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0,1,2,3")
    threads = [
        threading.Thread(
            target=start_spawned, args=(_toy, (d,), {"HIP_VISIBLE_DEVICES": d})
        )
        for d in "0123"
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(started) == [(d, d) for d in "0123"]
    assert os.environ["HIP_VISIBLE_DEVICES"] == "0,1,2,3"


class _DiesOnLoad:
    def __reduce__(self):
        import os

        return os._exit, (3,)


def test_the_pool_gives_up_on_dead_starts_and_drops_closed_maps():
    from aiter.moev2.tuning.pool import Pool

    dead = Pool(_DiesOnLoad(), start_timeout=2)
    with dead, pytest.raises(RuntimeError, match="no worker started in 2 s"):
        list(dead.map([("ok", 0)]))
    with Pool(_DiesOnLoad()) as dead:
        slot = dead.slots[0]
        slot.process.join()
        since = slot.started
        slot.restart()
        assert slot.started == since
    with Pool(_toy, devices=(None, None), timeout=60) as pool:
        first = pool.map([("hang", 0), ("ok", 1)])
        assert next(first)[0] == 1
        first.close()
        assert [slot.task for slot in pool.slots] == [None, None]
        second = pool.map([("ok", 2)])
        index, (value, _, _) = next(second)
        assert (index, value) == (0, 2)
        assert list(second) == []
        ready = next(slot for slot in pool.slots if slot.ready)
        since = ready.started
        ready.restart()
        assert ready.started > since


def test_inputs_decline_what_they_cannot_build():
    import dataclasses

    from aiter.moev2 import api
    from aiter.moev2.tuning import inputs as tin

    p = _mx(dtypes.fp4x2)
    big = dataclasses.replace(p, shape=dataclasses.replace(p.shape, m=65536))
    with pytest.raises(tin.Unsupported, match="M=65536 is not a dispatch bucket"):
        tin.build(big, device="cpu")
    with pytest.raises(
        tin.Unsupported, match="format .*float4_e2m1fn_x2 x .*, separated"
    ):
        tin._fhmoe_format(api.fhmoe_problem(p))
    with pytest.raises(tin.Unsupported, match="format .* separated"):
        tin._fhmoe_format(api.fhmoe_problem(_mx(dtypes.fp8)))
    args = (64, 7168, 384, 385, 7, dtypes.bf16, dtypes.fp8, dtypes.fp4x2)
    args += (QuantType.per_1x32, True, ActivationType.Silu, False, 0, 0)
    dsv4 = MoeProblem.from_legacy_key(
        *args, True, "interleave", arch="gfx950", cu_num=256
    )
    assert tin._fhmoe_format(api.fhmoe_problem(dsv4)) == "fp4"
    # a8w4 and MXFP8 build w1 with gate and up interleaved, the others separated.
    assert tin._format(dsv4) == "a8w4"
    mxfp8 = MoeProblem.from_legacy_key(
        *args[:7], dtypes.fp8, *args[8:], True, "interleave", arch="gfx950", cu_num=256
    )
    assert tin._format(mxfp8) == "mxfp8"
    with pytest.raises(tin.Unsupported, match="no input builder for gate mode sep"):
        tin._format(_mx(dtypes.fp8))
    with pytest.raises(tin.Unsupported, match="no input builder for gate mode inter"):
        tin._format(_mx(dtypes.fp4x2, gate_mode="interleave", gate_up_interleave=True))
    fp4_act = MoeProblem.from_legacy_key(
        *args[:6],
        dtypes.fp4x2,
        *args[7:],
        True,
        "interleave",
        arch="gfx950",
        cu_num=256,
    )
    with pytest.raises(tin.Unsupported, match="format .*, interleave gates"):
        tin._fhmoe_format(api.fhmoe_problem(fp4_act))
    with pytest.raises(tin.Unsupported, match="no input builder for a shared expert"):
        tin._format(api.fhmoe_problem(dsv4))


def test_inputs_hand_the_call_and_the_reference_the_callers_limit(monkeypatch):
    """A problem holds its clamp (a Swiglu one: 7.0 for the caller's None, None for
    inf); the call keys on the problem and the reference clamps as it only with the
    caller's limit that reads as that clamp."""
    from aiter.moev2.reference import torch_moe
    from aiter.moev2.tuning import inputs as tin

    stage1 = torch_moe.torch_moe_stage1
    seen = []

    def record(*args, swiglu_limit=None, **kwargs):
        seen.append(swiglu_limit)
        return stage1(*args, swiglu_limit=swiglu_limit, **kwargs)

    monkeypatch.setattr(torch_moe, "torch_moe_stage1", record)
    args = (16, 512, 256, 8, 2, dtypes.bf16, dtypes.bf16, dtypes.fp4x2)
    args += (QuantType.per_1x32, True, ActivationType.Swiglu, False, 0, 0)
    for limit in (None, math.inf, 3.0):
        p = MoeProblem.from_legacy_key(
            *args,
            is_shuffled=True,
            input_dtype=dtypes.bf16,
            arch="gfx950",
            cu_num=256,
            swiglu_limit=limit,
        )
        built = tin.build(p, device="cpu")
        assert built.call["swiglu_limit"] == limit
        assert seen[-1] == limit


@pytest.mark.parametrize("q_dtype_w", ["torch.float4_e2m1fn_x2", "torch.float8_e4m3fn"])
def test_inputs_call_a_table_s_fp8_mx_key_with_gate_up_interleaved(q_dtype_w):
    """The tuner reads an fp8-activation MXFP4 or MXFP8 key from a table as gfx950
    dispatch reads it, gate and up interleaved (`convert.problem_of`), and builds the
    call it keys: w1 interleaved and tagged so, and the gate mode named."""
    from aiter.moev2.dispatch import convert
    from aiter.moev2.tuning import cli
    from aiter.moev2.tuning import inputs as tin

    values = ("16", "512", "256", "8", "2", "ActivationType.Silu", "torch.bfloat16")
    values += ("torch.float8_e4m3fn", q_dtype_w, "QuantType.per_1x32", "1", "0")
    problem = cli.problem_of(dict(zip(convert.KEY_FIELDS, values)), "gfx950", 256)
    built = tin.build(problem, device="cpu")
    assert built.call["gate_mode"] == "interleave"
    assert built.call["w1"].gate_up_interleave is True
    assert tin.problem_of(built.call, "gfx950", 256).gate_mode == problem.gate_mode


def test_a_task_restarts_its_worker_when_the_device_is_gone(monkeypatch):
    from aiter.moev2.tuning import inputs as tin
    from aiter.moev2.tuning import measure as tm
    from aiter.moev2.tuning import task as tt
    from aiter.moev2.tuning.pool import Restart

    def no_builder(problem, seed):
        raise tin.Unsupported("no builder")

    task = tt.Task(_mx(dtypes.fp4x2), "a4w4")
    monkeypatch.setattr(tt, "_inputs", no_builder)
    assert tt.run(task).reason == "unsupported: no builder"
    monkeypatch.setattr(tt, "_inputs", lambda problem, seed: None)
    monkeypatch.setattr(tm, "measure", lambda *args, **kw: tm.Result("HIP error"))
    monkeypatch.setattr(tt, "device_usable", lambda: True)
    assert tt.run(task).reason == "HIP error"
    monkeypatch.setattr(tt, "device_usable", lambda: False)
    with pytest.raises(Restart) as raised:
        tt.run(task)
    assert raised.value.result.reason == "HIP error (device unusable)"

    def build_fault(problem, seed):
        raise RuntimeError("HIP fault")

    monkeypatch.setattr(tt, "_inputs", build_fault)
    with pytest.raises(Restart) as raised:
        tt.run(task)
    assert raised.value.result.reason == "RuntimeError: HIP fault (device unusable)"


def test_interleaved_alternates_the_order_and_keeps_failures_apart(monkeypatch):
    from types import SimpleNamespace

    from aiter.moev2.tuning import measure as tm

    runs = []

    def samples(fns, mode, iters, warmup, check):
        plan = fns[0][0]
        runs.append((plan, warmup))
        if plan == "raises":
            raise RuntimeError("HIP")
        if plan == "wrong":
            return [1.0], "copy 0, graph: mismatch"
        return [float(len(runs))], None

    monkeypatch.setattr(tm, "_calls", lambda inputs, free_bytes: ["c0", "c1"])
    monkeypatch.setattr(tm, "_verified", lambda inputs, r, err_ratio: r.declined)
    monkeypatch.setattr(tm, "plan_runner", lambda call, r: (r.plan, call))
    monkeypatch.setattr(tm, "_samples", samples)
    plans = ["a", "declined", "raises", "b", "wrong"]
    resolutions = [
        SimpleNamespace(plan=p, declined="declined: x" if p == "declined" else None)
        for p in plans
    ]
    results = tm.interleaved(None, resolutions, "graph", rounds=3, iters=5, warmup=7)
    assert runs == [
        ("a", 7),
        ("raises", 7),
        ("b", 7),
        ("wrong", 7),
        ("b", 0),
        ("a", 0),
        ("a", 0),
        ("b", 0),
    ]
    assert [r.reason for r in results] == [
        None,
        "declined: x",
        "RuntimeError: HIP",
        None,
        "copy 0, graph: mismatch",
    ]
    assert results[0].e2e.median_us == 6.0 and results[0].e2e.samples == 3
    assert results[3].e2e.median_us == 5.0

    def no_memory(inputs, free_bytes):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(tm, "_calls", no_memory)
    results = tm.interleaved(None, resolutions[:2], "graph")
    assert [r.reason for r in results] == ["RuntimeError: out of memory"] * 2


def test_rivals_give_a_result_per_plan_in_order(monkeypatch):
    from aiter.moev2.tuning import inputs as tin
    from aiter.moev2.tuning import measure as tm
    from aiter.moev2.tuning import task as tt
    from aiter.moev2.tuning.pool import Restart

    problem = _ptok()
    segments = _path_segments("a8w8_ptok")
    found, _ = tc.structures(problem, segments)
    plans = tuple(
        (tuple(s.name for s in sc.structure), tuple(next(sc.combinations()).items()))
        for sc in found[:2]
    )
    rivals = tt.Rivals(problem, "a8w8_ptok", ((None, None), *plans), rounds=2)
    seen = {}

    def interleaved(inputs, resolutions, mode, rounds, iters, warmup):
        seen.update(plans=[r.plan for r in resolutions], mode=mode, rounds=rounds)
        return [tm.Result(f"plan {i}") for i in range(len(resolutions))]

    monkeypatch.setattr(tt, "_inputs", lambda problem, seed: None)
    monkeypatch.setattr(tm, "interleaved", interleaved)
    monkeypatch.setattr(tt, "device_usable", lambda: True)
    results = tt.run(rivals)
    assert [r.reason for r in results] == ["plan 0", "plan 1", "plan 2"]
    expected = [resolver.resolve(problem, segments).plan] + [
        tt.plan_of(problem, "a8w8_ptok", *p).plan for p in plans
    ]
    assert seen == {"plans": expected, "mode": "graph", "rounds": 2}
    monkeypatch.setattr(tt, "device_usable", lambda: False)
    with pytest.raises(Restart) as raised:
        tt.run(rivals)
    assert [r.reason for r in raised.value.result] == [
        f"plan {i} (device unusable)" for i in range(3)
    ]

    def no_builder(problem, seed):
        raise tin.Unsupported("no builder")

    monkeypatch.setattr(tt, "_inputs", no_builder)
    assert [r.reason for r in tt.run(rivals)] == ["unsupported: no builder"] * 3


def _ptok(m=64):
    args = (m, 4096, 1024, 32, 4, dtypes.bf16, dtypes.fp8, dtypes.fp8)
    args += (QuantType.per_Token, True, ActivationType.Silu, False, 0, 0)
    return MoeProblem.from_legacy_key(
        *args, input_dtype=dtypes.bf16, arch="gfx950", cu_num=256
    )


def _us(params):
    import zlib

    return 10.0 + zlib.crc32(params.kernel.encode()) % 997 / 10.0


class _FakeMeasure:
    """`evaluate` for `search.tune`: a kernel's stage time is `_us` of it; a plan's end
    to end time the sum of its kernels' plus 3 us per segment (or `e2e(plan)` if
    given; a stage's `stage_us(candidate)` if given). Kernels in `fail` fail any run,
    in `fail_e2e` only end-to-end runs, in `fail_level1` only level-1 runs;
    `rivals(task)`, if given, answers `Rivals` tasks."""

    def __init__(
        self, fail=(), fail_e2e=(), e2e=None, rivals=None, stage_us=_us, fail_level1=()
    ):
        from aiter.moev2.migration import a8w8_ptok
        from aiter.moev2.tuning import search

        self.stage = {s.name: search.stage(s) for s in a8w8_ptok.SEGMENTS}
        self.fail, self.fail_e2e, self.e2e = set(fail), set(fail_e2e), e2e
        self.rivals, self.stage_us = rivals, stage_us
        self.fail_level1 = set(fail_level1)
        self.tasks = []

    def plan_us(self, structure, combo):
        if self.e2e is not None:
            return self.e2e(structure, combo)
        return sum(_us(c) for c in combo.values()) + 3.0 * len(structure)

    def result(self, task, structure, combo):
        from aiter.moev2.tuning.measure import Result, Timing

        timed_e2e = getattr(task, "e2e", True)
        segments = getattr(task, "segments", ())
        kernels = {c.kernel for c in combo.values()}
        if kernels & self.fail:
            return Result("mismatch: fake")
        if timed_e2e and kernels & self.fail_e2e:
            return Result("mismatch: fake end to end")
        if not timed_e2e and kernels & self.fail_level1:
            return Result("mismatch: fake level 1")
        mode = "graph"
        stages = {
            self.stage[name]: Timing(self.stage_us(c), 0.01, 10, mode)
            for name, c in combo.items()
            if segments and self.stage[name] in segments
        }
        e2e = Timing(self.plan_us(structure, combo), 0.01, 10, mode)
        return Result(e2e=e2e if timed_e2e else None, stages=stages)

    def __call__(self, tasks):
        from aiter.moev2.tuning.task import Rivals

        out = []
        for task in tasks:
            self.tasks.append(task)
            if isinstance(task, Rivals) and self.rivals is not None:
                out.append(self.rivals(task))
            elif isinstance(task, Rivals):
                out.append([self.result(task, s, dict(c)) for s, c in task.plans])
            else:
                out.append(self.result(task, task.structure, dict(task.candidates)))
        return out


def _best_by_brute_force(problem, fake):
    from aiter.moev2.migration import a8w8_ptok

    found, _ = tc.structures(problem, a8w8_ptok.SEGMENTS)
    best = {}
    for sc in found:
        times = [
            fake.plan_us(tuple(s.name for s in sc.structure), combo)
            for combo in sc.combinations()
            if not {c.kernel for c in combo.values()} & (fake.fail | fake.fail_e2e)
            and resolver.build(problem, sc.structure, combo).plan is not None
        ]
        if times:
            best[tuple(s.name for s in sc.structure)] = min(times)
    return best


def test_the_search_finds_the_fastest_plan_of_every_structure():
    from aiter.moev2.tuning import search
    from aiter.moev2.tuning.task import Task

    problem, fake = _ptok(), _FakeMeasure()
    settings = search.Settings(finalists_graph=3)
    outcomes = search.tune(problem, "a8w8_ptok", fake, settings)
    expected = _best_by_brute_force(problem, fake)
    ranked = [o for o in outcomes if o.rank is not None]
    assert len(expected) == 3 and len(ranked) == 3
    assert {o.structure: o.e2e.median_us for o in ranked} == pytest.approx(expected)
    assert [o.rank for o in ranked] == [1, 2, 3]
    assert ranked[0].e2e.median_us == min(expected.values())
    found, _ = tc.structures(problem, _path_segments("a8w8_ptok"))
    by_names = {tuple(s.name for s in sc.structure): sc.structure for sc in found}
    e2e_runs = {}
    for task in fake.tasks:
        built = resolver.build(problem, by_names[task.structure], dict(task.candidates))
        assert built.plan is not None
        assert isinstance(task, Task) and bool(task.segments) != task.e2e
        if task.e2e:
            e2e_runs[task.structure] = e2e_runs.get(task.structure, 0) + 1
    two_stage = [s for s in by_names if len(s) > 2]
    assert all(e2e_runs[s] <= settings.finalists_graph + 1 for s in two_stage)
    sums = {o.structure: o.sum_us for o in ranked if len(o.candidates) == 2}
    assert sums and sums == pytest.approx(
        {
            o.structure: sum(_us(c) for c in o.candidates.values())
            for o in ranked
            if len(o.candidates) == 2
        }
    )


def test_the_search_retries_bases_and_finalists_that_fail():
    from aiter.moev2.tuning import search

    problem, settings = _ptok(), search.Settings(finalists_graph=3)
    first = _FakeMeasure()
    search.tune(problem, "a8w8_ptok", first, settings)
    bases = [t for t in first.tasks if t.segments and len(t.segments) == 2]
    failing_base = {bases[0].candidates[0][1].kernel}
    fake = _FakeMeasure(fail=failing_base)
    outcomes = search.tune(problem, "a8w8_ptok", fake, settings)
    retried = [t for t in fake.tasks if t.segments and len(t.segments) == 2]
    failed = [t for t in retried if {c.kernel for _, c in t.candidates} & failing_base]
    assert len(failed) == 1 and len(retried) == len(bases) + 1
    assert (
        retried.index(failed[0]) < len(bases) <= retried.index(failed[0]) + len(bases)
    )
    expected = _best_by_brute_force(problem, fake)
    ranked = {o.structure: o.e2e.median_us for o in outcomes if o.rank is not None}
    assert ranked == pytest.approx(expected)

    two_stage = [o for o in outcomes if o.rank is not None and len(o.candidates) == 2]
    winner = min(two_stage, key=lambda o: o.rank)
    kernels = {c.kernel for c in winner.candidates.values()}
    fake = _FakeMeasure(fail_e2e=kernels)
    outcomes = search.tune(problem, "a8w8_ptok", fake, settings)
    again = next(o for o in outcomes if o.structure == winner.structure)
    assert (
        again.rank is not None
        and not {c.kernel for c in again.candidates.values()} & kernels
    )
    runs = [t for t in fake.tasks if t.e2e and t.structure == winner.structure]
    assert settings.finalists_graph < len(runs) <= 2 * settings.finalists_graph + 1

    clean = search.tune(problem, "a8w8_ptok", _FakeMeasure())
    unranked = {o.structure: o.reason for o in clean if o.rank is None}
    assert unranked[("sort.flat", "asm.fmoe_1stage")].startswith(
        "no passing plan: declined: no segment runs 1-stage "
    )
    assert all(unranked.values())
    every = _FakeMeasure(fail={c.kernel for t in first.tasks for _, c in t.candidates})
    outcomes = search.tune(problem, "a8w8_ptok", every)
    assert all(o.rank is None for o in outcomes)
    assert {o.structure: o.reason for o in outcomes if o.structure in unranked} == (
        unranked
    )
    ranked_before = [o for o in outcomes if o.structure not in unranked]
    assert {o.reason.split(" (and")[0] for o in ranked_before} == {
        "no passing plan: mismatch: fake",
        "no level 1 result: base: mismatch: fake",
    }


def test_a_wrong_output_is_a_correctness_failure_however_its_reason_is_wrapped():
    import torch

    from aiter.moev2.tuning import measure
    from aiter.moev2.tuning.task import DEVICE_UNUSABLE

    ref = torch.ones(4, 8)
    assert measure.check_output(ref, ref) is None
    # A wrong shape too, whether it would broadcast against `ref` or not.
    for out in (
        torch.full_like(ref, float("nan")),
        torch.zeros_like(ref),
        -ref,
        ref[:1],
        torch.ones(4, 4),
    ):
        reason = measure.check_output(out, ref)
        assert measure.correctness_failure(reason), reason
        wrapped = f"rank 3: copy 1, graph: {reason}{DEVICE_UNUSABLE}"
        assert measure.correctness_failure(wrapped)
    assert measure.correctness_failure("declined: no segment runs it")
    for reason in (
        "RuntimeError: HIP out of memory",
        "worker died",
        "unsupported: no inputs",
        "0 results for 2 plans",
    ):
        assert not measure.correctness_failure(reason), reason


def test_the_search_times_near_ties_again_and_prefers_fewer_segments():
    from aiter.moev2.tuning import cli, search
    from aiter.moev2.tuning.measure import Result, Timing
    from aiter.moev2.tuning.task import Rivals

    problem, every = _ptok(), search.Settings(max_rivals=1000)

    def even(structure, combo):
        return 100.0

    fake = _FakeMeasure(e2e=even)
    outcomes = search.tune(problem, "a8w8_ptok", fake, every)
    rivals = [t for t in fake.tasks if isinstance(t, Rivals)]
    runs = [t for t in fake.tasks if getattr(t, "e2e", False)]
    assert len(rivals) == 1 and len(rivals[0].plans) == len(runs)
    ranked = [o for o in outcomes if o.rank is not None]
    assert len(ranked) == 3
    assert [len(o.structure) for o in ranked] == sorted(
        len(o.structure) for o in ranked
    )
    assert all(
        f"timed again in turn with {len(runs) - 1} more" in o.notes for o in ranked
    )

    capped = _FakeMeasure(e2e=even)
    search.tune(problem, "a8w8_ptok", capped, search.Settings(max_rivals=2))
    (rivals,) = [t for t in capped.tasks if isinstance(t, Rivals)]
    assert len(rivals.plans) == 2 and len({s for s, _ in rivals.plans}) == 2

    fake = _FakeMeasure(e2e=lambda structure, combo: 100.0 * len(structure))
    spread = search.tune(problem, "a8w8_ptok", fake, every)
    (rivals,) = [t for t in fake.tasks if isinstance(t, Rivals)]
    assert {s for s, _ in rivals.plans} == {spread[0].structure}
    assert all("timed again" not in o.notes for o in spread[1:])

    # Timing again failing to run all of them ranks them by their level-2 times, and
    # says so: a warning in the log, a note on each, and the CLI's summary line.
    def each_fails(task):
        return [Result(f"RuntimeError: {i % 2}") for i in range(len(task.plans))]

    for answer, why in (
        (lambda task: Result("worker died"), "worker died"),
        (lambda task: [Result("no copies")] * len(task.plans), "no copies"),
        (lambda task: [], "0 results for"),
        (each_fails, "RuntimeError: 0; RuntimeError: 1"),
    ):
        lines = []
        again = search.tune(
            problem,
            "a8w8_ptok",
            _FakeMeasure(e2e=even, rivals=answer),
            every,
            log=lines.append,
        )
        assert [o.structure for o in again] == [o.structure for o in outcomes]
        ranked = [o for o in again if o.rank is not None]
        assert len(ranked) == 3
        note = f"{search.UNCONFIRMED_NOTE}: timing again in turn failed for all"
        assert all(note in o.notes and why in o.notes for o in ranked), why
        (warning,) = [line for line in lines if line.startswith("WARNING")]
        assert why in warning and "rank by their level-2 times" in warning
        assert cli._summary(again).endswith(f"({search.UNCONFIRMED_NOTE}: see above)")
    assert search.UNCONFIRMED_NOTE not in cli._summary(outcomes)
    assert cli._summary([]) == "no plan"

    # A plan whose output is wrong timed again never ranks: with every near-tied plan
    # wrong and nothing else left, no plan wins; of a mix, those that failed to run
    # keep their level-2 times.
    def wrong(task):
        return [Result(f"copy 0, graph: mismatch: {i}") for i in range(len(task.plans))]

    lines = []
    fake = _FakeMeasure(e2e=even, rivals=wrong)
    none = search.tune(problem, "a8w8_ptok", fake, every, log=lines.append)
    assert all(o.rank is None for o in none) and cli._summary(none).startswith(
        "no plan"
    )
    (rivals,) = [t for t in fake.tasks if isinstance(t, Rivals)]
    tied = {s for s, _ in rivals.plans}
    assert all(
        o.reason.startswith("timed again: copy 0, graph: mismatch: ")
        for o in none
        if o.structure in tied
    )
    assert not any(line.startswith("WARNING") for line in lines)

    def first_wrong(task):
        return [
            (
                Result("mismatch: wrong")
                if s == task.plans[0][0]
                else Result("worker died")
            )
            for s, _ in task.plans
        ]

    fake = _FakeMeasure(e2e=even, rivals=first_wrong)
    mixed = search.tune(problem, "a8w8_ptok", fake, every)
    (rivals,) = [t for t in fake.tasks if isinstance(t, Rivals)]
    wrong_one = next(o for o in mixed if o.structure == rivals.plans[0][0])
    assert wrong_one.rank is None and wrong_one.reason == "timed again: mismatch: wrong"
    ranked = [o for o in mixed if o.rank is not None]
    assert len(ranked) == 2
    assert all("worker died" in o.notes and "mismatch" not in o.notes for o in ranked)

    def first_fails(task):
        timing = Timing(100.0, 0.01, 10, "graph")
        return [Result("mismatch: once"), *(Result(e2e=timing) for _ in task.plans[1:])]

    once = _FakeMeasure(e2e=even, rivals=first_fails)
    again = search.tune(problem, "a8w8_ptok", once, every)
    (rivals,) = [t for t in once.tasks if isinstance(t, Rivals)]
    kept = next(o for o in again if o.structure == rivals.plans[0][0])
    assert kept.rank is not None and kept.candidates != dict(rivals.plans[0][1])
    assert "another plan failed timed again: mismatch: once" in kept.notes

    def by_cov(low):
        def answer(task):
            return [
                Result(e2e=Timing(100.0, 0.01 if low in s else 0.05, 10, "graph"))
                for s, _ in task.plans
            ]

        return answer

    for low, high in (("asm.stage1", "ck.gemm1"), ("ck.gemm1", "asm.stage1")):
        again = search.tune(
            problem, "a8w8_ptok", _FakeMeasure(e2e=even, rivals=by_cov(low)), every
        )
        five = [
            o.structure for o in again if o.rank is not None and len(o.structure) == 5
        ]
        assert low in five[0] and high in five[1]

    def first_structure_fails(task):
        timing = Timing(100.0, 0.01, 10, "graph")
        return [
            Result("mismatch: fake") if s == task.plans[0][0] else Result(e2e=timing)
            for s, _ in task.plans
        ]

    one_failing = _FakeMeasure(e2e=even, rivals=first_structure_fails)
    again = search.tune(problem, "a8w8_ptok", one_failing, every)
    (rivals,) = [t for t in one_failing.tasks if isinstance(t, Rivals)]
    dropped = next(o for o in again if o.structure == rivals.plans[0][0])
    assert dropped.rank is None and dropped.reason == "timed again: mismatch: fake"
    assert dropped.candidates == dict(rivals.plans[0][1]) and dropped.notes == ""
    assert dropped.e2e.median_us == 100.0
    assert [o.rank for o in again if o.rank is not None] == [1, 2]


def test_the_search_times_near_ties_of_one_structure_again():
    from aiter.moev2.tuning import search
    from aiter.moev2.tuning.measure import Result, Timing
    from aiter.moev2.tuning.task import Rivals

    problem = _ptok()

    def level2(structure, combo):
        return 100.0 + sum(_us(c) for c in combo.values()) / 1000

    def reversed_(task):
        return [
            Result(e2e=Timing(200.0 - level2(s, dict(c)), 0.01, 10, "graph"))
            for s, c in task.plans
        ]

    fake = _FakeMeasure(e2e=level2, rivals=reversed_)
    outcomes = search.tune(problem, "a8w8_ptok", fake, search.Settings(max_rivals=1000))
    (rivals,) = [t for t in fake.tasks if isinstance(t, Rivals)]
    runs = defaultdict(list)
    for t in fake.tasks:
        if getattr(t, "e2e", False):
            runs[t.structure].append(level2(t.structure, dict(t.candidates)))
    assert len(rivals.plans) == sum(map(len, runs.values()))
    several = [s for s, us in runs.items() if len(us) > 1]
    assert several
    for o in outcomes:
        if o.rank is not None and o.structure in several:
            assert level2(o.structure, o.candidates) == max(runs[o.structure])
            assert o.e2e.median_us == pytest.approx(200.0 - max(runs[o.structure]))


def test_the_search_runs_the_current_plan_besides_the_finalists(monkeypatch):
    import re

    from aiter.moev2.tuning import search
    from aiter.moev2.tuning.measure import Result, Timing

    monkeypatch.delenv("AITER_BYPASS_TUNE_CONFIG", raising=False)
    _use_tables(monkeypatch)
    # A key with a shipped tuned row on a two-stage CK plan.
    args = (1, 5120, 1536, 40, 8, dtypes.bf16, dtypes.fp8, dtypes.fp8)
    args += (QuantType.per_Token, True, ActivationType.Silu, False, 0, 0)
    problem = MoeProblem.from_legacy_key(
        *args, input_dtype=dtypes.bf16, arch="gfx950", cu_num=256
    )
    found, _ = tc.structures(problem, _path_segments("a8w8_ptok"))
    (i, today), why = search.current(problem, "a8w8_ptok", found)
    names = tuple(s.name for s in found[i].structure)
    assert why is None and len(names) == 5
    kernels = {c.kernel for c in today.values()}
    settings = search.Settings(finalists_graph=3)

    def fast_today(structure, combo):
        return 50.0 if combo == today else 100.0

    def slow_alone(c):
        return 1000.0 if c.kernel in kernels else _us(c)

    fake = _FakeMeasure(e2e=fast_today, stage_us=slow_alone)
    outcomes = search.tune(problem, "a8w8_ptok", fake, settings)
    winner = outcomes[0]
    assert winner.structure == names and winner.candidates == today
    assert search.CURRENT_NOTE in winner.notes.split("; ")
    runs = [dict(t.candidates) for t in fake.tasks if t.e2e and t.structure == names]
    assert len(runs) == settings.finalists_graph + 1 and runs.count(today) == 1

    lead = next(run for run in runs if run != today)
    broken = next(c.kernel for c in lead.values() if c.kernel not in kernels)
    refill = _FakeMeasure(e2e=fast_today, stage_us=slow_alone, fail_e2e={broken})
    search.tune(problem, "a8w8_ptok", refill, settings)
    passing = [
        dict(t.candidates)
        for t in refill.tasks
        if t.e2e
        and t.structure == names
        and broken not in {c.kernel for _, c in t.candidates}
    ]
    assert len(passing) == settings.finalists_graph + 1 and today in passing

    plan = resolver.resolve(problem, _path_segments("a8w8_ptok")).plan
    assert tc.plan_candidates(problem, plan) == today
    choice = next(c for c in plan.segments if c.segment.name == "ck.gemm1")
    other = 64 if today["ck.gemm1"]["block_m"] != 64 else 32
    moved = dataclasses.replace(choice, params=Params(choice.params, block_m=other))
    segments = tuple(moved if c is choice else c for c in plan.segments)
    assert (
        tc.plan_candidates(problem, dataclasses.replace(plan, segments=segments))
        == "ck.gemm1"
    )

    def fast_alone(c):
        return 1.0 if c.kernel in kernels else _us(c)

    first = _FakeMeasure(stage_us=fast_alone)
    search.tune(problem, "a8w8_ptok", first, settings)
    runs = [dict(t.candidates) for t in first.tasks if t.e2e and t.structure == names]
    assert len(runs) == settings.finalists_graph + 1 and runs.count(today) == 1

    gemm1 = today["ck.gemm1"].kernel
    others = tc.Filters(regex=f"^(?!{re.escape(gemm1)}$)")
    outcomes = search.tune(problem, "a8w8_ptok", _FakeMeasure(), settings, others)
    assert f"{search.CURRENT_NOTE}: ck.gemm1 {gemm1} is filtered out" in (
        outcomes[0].notes.split("; ")
    )

    failing = _FakeMeasure(fail_e2e={gemm1})
    outcomes = search.tune(problem, "a8w8_ptok", failing, settings)
    assert f"{search.CURRENT_NOTE}: failed: mismatch: fake end to end" in outcomes[
        0
    ].notes.split("; ")

    def slow_today(structure, combo):
        return 100.4 if combo == today else 100.0

    outcomes = search.tune(problem, "a8w8_ptok", _FakeMeasure(e2e=slow_today), settings)
    assert outcomes[0].candidates != today
    assert f"{search.CURRENT_NOTE}: 100.4 us" in outcomes[0].notes.split("; ")

    def today_fails(task):
        timing = Timing(100.0, 0.01, 10, "graph")
        return [
            Result("mismatch: fake again") if dict(c) == today else Result(e2e=timing)
            for _, c in task.plans
        ]

    again = _FakeMeasure(e2e=slow_today, rivals=today_fails)
    outcomes = search.tune(problem, "a8w8_ptok", again, settings)
    assert f"{search.CURRENT_NOTE}: failed timed again: mismatch: fake again" in (
        outcomes[0].notes.split("; ")
    )

    alone = _FakeMeasure(
        fail_level1={c.kernel for cs in found[i].candidates.values() for c in cs}
    )
    outcomes = search.tune(problem, "a8w8_ptok", alone, settings)
    only = next(o for o in outcomes if o.structure == names)
    assert only.candidates == today and search.CURRENT_NOTE in only.notes.split("; ")
    assert any(
        n.startswith("only the current plan ran, no level 1")
        for n in only.notes.split("; ")
    )
    alone = _FakeMeasure(
        fail_level1=alone.fail_level1, e2e=slow_today, rivals=today_fails
    )
    outcomes = search.tune(problem, "a8w8_ptok", alone, settings)
    dropped = next(o for o in outcomes if o.structure == names)
    assert dropped.rank is None and dropped.candidates == today
    assert dropped.reason == "timed again: mismatch: fake again"
    assert dropped.notes == search.CURRENT_NOTE

    real = resolver.resolve

    def changed(plan_params=None, gemm1_params=None, ksplit=None):
        def resolve(problem, segments, *args, row=None, **kwargs):
            resolution = real(problem, segments, *args, row=row, **kwargs)
            # `build` resolves its candidate row: only dispatch's own plan changes.
            if row is not None:
                return resolution
            plan, metadata = resolution.plan, resolution.metadata
            if plan_params is not None:
                params = Params(plan.params, **plan_params)
                plan = dataclasses.replace(plan, params=params)
            if gemm1_params is not None:
                segments = tuple(
                    (
                        dataclasses.replace(c, params=Params(c.params, **gemm1_params))
                        if c.segment.name == "ck.gemm1"
                        else c
                    )
                    for c in plan.segments
                )
                plan = dataclasses.replace(plan, segments=segments)
            if ksplit is not None:
                metadata = dataclasses.replace(metadata, ksplit=ksplit)
            return dataclasses.replace(resolution, plan=plan, metadata=metadata)

        return resolve

    assert real(problem, _path_segments("a8w8_ptok")).metadata.ksplit <= 1
    for same in (
        changed(plan_params={"ksplit": 7, "tuned": True}),
        changed(gemm1_params={"tuned": True}),
        changed(ksplit=-1),
        changed(ksplit=1),
    ):
        monkeypatch.setattr(resolver, "resolve", same)
        assert search.current(problem, "a8w8_ptok", found) == ((i, today), None)
    monkeypatch.setattr(resolver, "resolve", changed(ksplit=7))
    assert search.current(problem, "a8w8_ptok", found) == (
        None,
        "its candidates build another plan than dispatch runs",
    )


def test_the_search_declines_what_it_cannot_measure():
    from aiter.moev2.tuning import search

    fake = _FakeMeasure()
    (outcome,) = search.tune(_ptok(m=65), "a8w8_ptok", fake)
    assert outcome.structure == () and outcome.rank is None
    assert outcome.reason.startswith("unsupported: M=65 is not a dispatch bucket")
    assert not fake.tasks


def test_level_one_groups_and_base_order():
    from aiter.moev2.tuning import search

    a = Params(block_m=32, nt=False, kernel="a")
    b = Params(block_m=32, nt=True, kernel="b")
    c = Params(block_m=64, nt=False, kernel="c")
    any_bm = Params(kernel="d")
    groups = dict(search.groups({"s1": (a, b, c), "s2": (any_bm,)}))
    assert groups == {
        (32, False): {"s1": [a], "s2": [any_bm]},
        (32, True): {"s1": [b], "s2": [any_bm]},
        (64, False): {"s1": [c], "s2": [any_bm]},
    }
    order = list(search.base_order({"s1": [a, b, c], "s2": [a, b]}))
    assert order[:3] == [(0, 0), (1, 1), (2, 0)]
    assert sorted(order) == sorted(itertools.product(range(3), range(2)))


def test_level_one_keeps_the_top_k_and_those_within_eps():
    from aiter.moev2.tuning import search

    timed = [(10.3, "d"), (10.0, "a"), (11.0, "e"), (10.25, "c"), (10.2, "b")]
    kept = search.keep(timed, search.Settings(top_k=1, eps=0.03))
    assert [c for _, c in kept] == ["a", "b", "c", "d"]
    kept = search.keep(timed, search.Settings(top_k=2, eps=0.0))
    assert [c for _, c in kept] == ["a", "b"]
    assert search.keep([], search.Settings()) == []


def test_the_search_notes_an_inline_sort_winner(monkeypatch):
    from aiter.moev2.tuning import search

    outcomes = search.tune(_ptok(), "a8w8_ptok", _FakeMeasure())
    assert not any(search.INLINE_SORT_NOTE in o.notes for o in outcomes)
    monkeypatch.setattr(search, "_is_mxfp4_inline_sort", lambda metadata: True)
    outcomes = search.tune(_ptok(), "a8w8_ptok", _FakeMeasure())
    ranked = [o for o in outcomes if o.rank is not None]
    assert ranked and all(search.INLINE_SORT_NOTE in o.notes for o in ranked)


def test_the_cli_tunes_fhmoe_keys_of_a_named_fhmoe_table(tmp_path, monkeypatch):
    """`--fhmoe-table`: the keys name the dedicated table as the workers' calls do, and
    the workers read the file named (here a copy of the shipped table)."""
    import os
    import shutil

    from aiter.jit.core import AITER_CONFIGS
    from aiter.jit.utils import chip_info
    from aiter.moev2 import envs
    from aiter.moev2.dispatch import tuned, tuned_table
    from aiter.moev2.migration import fhmoe
    from aiter.moev2.tuning import cli

    seen = {}

    class NoPool:
        def __init__(self, handler, devices, timeout):
            # What the workers it would start inherit.
            seen["table"] = os.environ.get("AITER_CONFIG_FHMOE")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    tuned_keys = []

    def tune(problem, path, evaluate, settings, filters, log):
        tuned_keys.append((problem, path))
        return []

    monkeypatch.delenv("AITER_CONFIG_FHMOE", raising=False)
    monkeypatch.setattr(cli, "Pool", NoPool)
    monkeypatch.setattr(cli, "tune", tune)
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(chip_info, "get_cu_num", lambda: 256)
    table = tmp_path / "my.csv"
    shutil.copy(tuned_table.CONFIGS / "tuned_fhmoe.csv", table)
    keys = tmp_path / "keys.csv"
    keys.write_text(
        ",".join(convert.KEY_FIELDS) + "\n"
        "64,7168,384,385,7,ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fn,"
        "torch.float4_e2m1fn_x2,QuantType.per_1x32,1,0\n"
        "64,6144,256,257,9,ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fn,"
        "torch.float8_e4m3fn,QuantType.per_1x32,1,0\n"
    )
    argv = [str(keys), "-o", str(tmp_path / "out.csv"), "--devices", "0", "--fhmoe"]
    try:
        assert cli.main([*argv, "--fhmoe-table", str(table)]) == 0
        assert seen["table"] == str(table.resolve())
        assert [path for _, path in tuned_keys] == ["fhmoe", "fhmoe"]
        assert {p.extras["tuned_table"] for p, _ in tuned_keys} == {
            fhmoe._fhmoe_config_file()
        }
        # v2 reads the file named: its fp8-weight key is declared, and its rows are
        # read through AITER_MOEV2_TUNED_TABLE in replace mode.
        assert fhmoe._declares_mxfp8(6144, 256, 257, 9)
        assert envs.tuned_table() == ((str(table.resolve()),), "replace")
        assert envs.legacy_tuned_tables(fhmoe=True) == ()
        assert all(tuned_table.lookup(p).cells for p, _ in tuned_keys)
        for named, error in (
            (tmp_path / "missing.csv", "no such file"),
            (table, "are both set"),
        ):
            if error == "are both set":
                monkeypatch.setenv(envs.AITER_MOEV2_TUNED_TABLE, str(table))
                monkeypatch.setenv(envs.AITER_MOEV2_TUNED_TABLE_MODE, "override")
                tuned.clear_cache()
            with pytest.raises(ValueError, match=error):
                cli.use_fhmoe_table(str(named))
    finally:
        monkeypatch.undo()
        # `use_fhmoe_table` sets them outside monkeypatch.
        for name in (
            "AITER_CONFIG_FHMOE",
            envs.AITER_MOEV2_TUNED_TABLE,
            envs.AITER_MOEV2_TUNED_TABLE_MODE,
        ):
            os.environ.pop(name, None)
        AITER_CONFIGS.get_config_file.cache_clear()
        tuned.clear_cache()


def test_the_cli_writes_winners_logs_every_structure_and_resumes(tmp_path, monkeypatch):
    import csv

    from aiter.jit.utils import chip_info
    from aiter.moev2.dispatch import tuned_plans
    from aiter.moev2.tuning import cli, search

    class NoPool:
        def __init__(self, handler, devices, timeout):
            assert devices == ["3", "4"] and timeout == 60.0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    tuned_keys = []

    def tune(problem, path, evaluate, settings, filters, log):
        tuned_keys.append((problem, path, settings.top_k))
        return search.tune(problem, path, _FakeMeasure(), settings, filters)

    monkeypatch.setattr(cli, "Pool", NoPool)
    monkeypatch.setattr(cli, "tune", tune)
    # A multi-target build (GPU_ARCHS) names another arch than the GPU's.
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(chip_info, "get_gfx", lambda: "gfx942")
    monkeypatch.setattr(chip_info, "get_cu_num", lambda: 256)
    keys = tmp_path / "keys.csv"
    keys.write_text(
        ",".join(convert.KEY_FIELDS) + "\n"
        "64,4096,1024,32,4,ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fn,"
        "torch.float8_e4m3fn,QuantType.per_Token,1,0\n"
    )
    out = tmp_path / "plans" / "out.csv"
    argv = [str(keys), "-o", str(out), "--devices", "3,4", "--timeout", "60"]
    assert cli.main([*argv, "--top-k", "5"]) == 0
    assert tuned_keys == [(_ptok(), "a8w8_ptok", 5)]

    def read(name):
        with open(name, newline="") as f:
            reader = csv.DictReader(f)
            return reader.fieldnames, list(reader)

    expected = search.tune(_ptok(), "a8w8_ptok", _FakeMeasure(), search.Settings(5))
    winner = expected[0]
    assert winner.rank == 1 and any(o.reason for o in expected)
    columns, rows = read(out)
    assert columns == list(tuned_plans.COLUMNS)
    assert [r["structure"] for r in rows] == [" | ".join(winner.structure)]
    assert tuned_plans.decode_candidates(rows[0]["candidates"]) == winner.candidates
    assert rows[0]["e2e_us"] == f"{winner.e2e.median_us:.3f}"
    assert rows[0]["mode"] == winner.e2e.mode
    log_file = tmp_path / "plans" / "out.log.csv"
    columns, logged = read(log_file)
    assert columns == list(cli.LOG_COLUMNS)
    assert [r["structure"] for r in logged] == [
        " | ".join(o.structure) for o in expected
    ]
    assert [r["rank"] for r in logged] == [str(o.rank or "") for o in expected]
    assert [r["reason"] for r in logged] == [o.reason or "" for o in expected]
    assert {tuple(r[c] for c in tuned_plans.KEY_COLUMNS) for r in rows + logged} == {
        tuned_plans.key_values(_ptok())
    }
    written, log_text = out.read_text(), log_file.read_text()
    assert cli.main([*argv[:4], " 3, 4,", *argv[5:]]) == 0
    assert len(tuned_keys) == 1 and out.read_text() == written
    assert log_file.read_text() == log_text
    # A run killed mid-row: its unterminated last rows are dropped, the key tuned again.
    plan_header = written[: written.index("\n") + 1]
    log_rows = log_text[log_text.index("\n") + 1 :]
    out.write_text(written[: len(plan_header) + 30])
    log_file.write_text(log_text + log_rows[:30])
    assert cli.main([*argv, "--top-k", "5"]) == 0
    assert len(tuned_keys) == 2 and out.read_text() == written
    assert log_file.read_text() == log_text + log_rows

    def unsupported(problem, path, evaluate, settings, filters, log):
        tuned_keys.append((problem, path, settings.top_k))
        return [search.Outcome((), reason="unsupported: no")]

    monkeypatch.setattr(cli, "tune", unsupported)
    nothing = tmp_path / "nothing.csv"
    custom = tmp_path / "custom.csv"
    custom.write_text("a,b\n1,2\n")
    again = [str(keys), "-o", str(nothing), *argv[3:], "--log-file", str(custom)]
    assert cli.main(again) == 0 and cli.main(again) == 0
    assert len(tuned_keys) == 4  # no winner, no row: tuned again
    assert read(nothing) == (list(tuned_plans.COLUMNS), [])
    assert custom.read_text() == "a,b\n1,2\n"
    columns, logged = read(tmp_path / "custom.csv.1")
    assert columns == list(cli.LOG_COLUMNS)
    assert [(r["structure"], r["reason"]) for r in logged] == [
        ("", "unsupported: no")
    ] * 2
    assert not (tmp_path / "nothing.log.csv").exists()
    empty_log = tmp_path / "empty.log.csv"
    empty_log.touch()
    assert cli.main([*again[:-1], str(empty_log)]) == 0
    assert read(empty_log)[0] == list(cli.LOG_COLUMNS)
    assert not (tmp_path / "empty.log.csv.1").exists()
    with pytest.raises(SystemExit):
        cli.main([*again, "--log-file", str(nothing)])
    assert read(nothing) == (list(tuned_plans.COLUMNS), [])
    other = tmp_path / "other.csv"
    other.write_text("token,path\n")
    with pytest.raises(ValueError, match="other columns than a v2 plan file"):
        cli.main([str(keys), "-o", str(other), "--devices", "0"])


# A legacy tuned row of `_ptok()`, with the CK kernels a shipped gfx950 row names.
_PTOK_ROW = dict(
    gfx="gfx950",
    cu_num="256",
    **dict(
        zip(
            convert.KEY_FIELDS,
            ("64", "4096", "1024", "32", "4", "ActivationType.Silu", "torch.bfloat16")
            + ("torch.float8_e4m3fn", "torch.float8_e4m3fn", "QuantType.per_Token")
            + ("1", "0"),
        )
    ),
    block_m="32",
    ksplit="0",
    us1="20.0",
    kernelName1="moe_ck2stages_gemm1_256x32x64x256_1x4_TypeCast_v1_Nswizzle0_Quant2_"
    "MulRoutedWeight0_silu_F8_F8_B16",
    err1="0.0%",
    us2="10.0",
    kernelName2="moe_ck2stages_gemm2_256x32x128x256_1x4_TypeCast_v1_Nswizzle0_Quant2_"
    "MulRoutedWeight1_F8_F8_B16",
    err2="0.0%",
    us="30.0",
    run_1stage="0",
    _tag="",
)


def _legacy_table(path, changes, columns=()):
    """A legacy tuned table at `path`: a row per dict of `changes` to `_PTOK_ROW`."""
    import csv

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, [*_PTOK_ROW, *columns])
        writer.writeheader()
        writer.writerows({**_PTOK_ROW, **c} for c in changes)
    return path


def test_run_config_reads_each_key_of_the_tables_once(tmp_path):
    """`--run-config` times each key of this GPU's rows once, in table order; a later
    row of a key is reported unused, the rows it does not time are reported with the
    reason, the rows of another GPU counted, the replaced rows left out."""
    import csv

    from aiter.moev2.dispatch import tuned_plans
    from aiter.moev2.tuning import cli, search
    from aiter.moev2.tuning import run_config as rc

    legacy = _legacy_table(
        tmp_path / "legacy.csv",
        [
            {},
            {"kernelName1": "other"},
            {"gfx": "gfx942", "cu_num": "304"},
            {"_tag": "flydsl_fallback"},
            {"act_type": "ActivationType.Nothing"},
            {"gfx": "", "cu_num": "", "token": "128", "us": ""},
        ],
    )
    winner = search.tune(_ptok(256), "a8w8_ptok", _FakeMeasure())[0]
    keys = tuned_plans.key_values(_ptok(256))
    plan_row = cli._plan_row(keys, "a8w8_ptok", winner)
    collective = dict(zip(tuned_plans.PARALLEL_COLUMNS, ("8", "ar", "True", "mi355x")))
    plans = tmp_path / "plans.csv"
    with open(plans, "w", newline="") as f:
        writer = csv.DictWriter(f, tuned_plans.COLUMNS)
        writer.writeheader()
        writer.writerow(plan_row)
        writer.writerow({**plan_row, "path": "other"})
        writer.writerow({**plan_row, **collective, "path": "comm_fused"})
    fhmoe = _legacy_table(
        tmp_path / "fhmoe.csv",
        [dict.fromkeys(("shared_expert_id", "hidden_pad", "intermediate_pad"), "0")],
        columns=("shared_expert_id", "hidden_pad", "intermediate_pad", "gate_mode"),
    )
    lines = []
    rows = rc.read_rows([legacy, plans, fhmoe], "gfx950", 256, log=lines.append)
    assert lines == ["skipped 1 rows of another gfx or CU count"]
    assert [(r.label, r.status) for r in rows] == [
        (f"{legacy}:2", None),
        (f"{legacy}:3", rc.UNUSED),
        (f"{legacy}:6", rc.ERROR),
        (f"{legacy}:7", None),
        (f"{plans}:2", None),
        (f"{plans}:4", rc.ERROR),
        (f"{fhmoe}:2", rc.ERROR),
    ]
    timed = [r for r in rows if r.status is None]
    assert [r.problem for r in timed] == [_ptok(), _ptok(128), _ptok(256)]
    assert [r.table_us for r in timed] == [30.0, None, winner.e2e.median_us]
    assert [r.keys for r in timed] == [
        tuned_plans.key_values(p) for p in (_ptok(), _ptok(128), _ptok(256))
    ]
    assert all(r.tuned for r in timed)
    assert rows[1].reason == f"the row of {legacy}:2 of this key is read first"
    assert rows[2].reason.startswith("the key is not read: ")
    assert rows[2].keys[7] == "ActivationType.Nothing"
    assert rows[5].reason == (
        "a TP row (path comm_fused): --run-config does not time collectives"
    )
    assert rows[6].reason.startswith("an FHMoE row")
    untuned = rc.read_rows([legacy], "gfx950", 256, False, 5.0, log=lines.append)
    assert not any(r.tuned for r in untuned)
    clamped = rc.with_swiglu_limit(_ptok(), 5.0)
    assert clamped.activation.swiglu_limit == 5.0
    assert untuned[0].problem == clamped


def test_run_config_reports_each_row_with_its_status():
    from aiter.moev2.dispatch import tuned_plans
    from aiter.moev2.tuning import measure as tm
    from aiter.moev2.tuning import run_config as rc
    from aiter.moev2.tuning.pool import Failed

    keys = tuned_plans.key_values(_ptok())
    row = rc.Row("t.csv:2", keys, _ptok(), 30.0, True)
    timing = tm.Timing(31.5, 0.02, 50, "graph")
    ran = rc.Measured("a8w8_ptok", "the plan", "exact", True, "", timing, 0.01, 1e-3)
    assert rc.status(row, ran) == (rc.OK, "")
    unused = dataclasses.replace(ran, used=False, lookup="none")
    assert rc.status(row, unused) == (
        rc.UNUSED,
        "dispatch runs the plan, not the row (none)",
    )
    assert rc.status(dataclasses.replace(row, tuned=False), unused) == (rc.OK, "")
    for reason, expected in (
        ("copy 1, graph: mismatch: error ratio 0.5 > 0.1, cos", rc.MISMATCH),
        ("non-finite output", rc.MISMATCH),
        ("all-zero output", rc.MISMATCH),
        ("declined: a8w8_ptok: no", rc.ERROR),
        ("unsupported: no input builder for g1u0", rc.ERROR),
        ("RuntimeError: HIP error", rc.ERROR),
    ):
        assert rc.status(row, dataclasses.replace(ran, reason=reason)) == (
            expected,
            reason,
        )
    lost = Failed("worker died (exit code 9)")
    assert rc.status(row, lost) == (rc.ERROR, lost.reason)
    skipped = rc.Row("t.csv:3", keys, status=rc.UNUSED, reason="read first")
    assert rc.status(skipped, None) == (rc.UNUSED, "read first")

    line = rc.report_row(row, ran)
    assert list(line) == list(rc.REPORT_COLUMNS)
    assert {c: line[c] for c in tuned_plans.KEY_COLUMNS} == dict(
        zip(tuned_plans.KEY_COLUMNS, keys)
    )
    assert line == {
        **line,
        "table_row": "t.csv:2",
        "path": "a8w8_ptok",
        "plan": "the plan",
        "lookup": "exact",
        "table_us": "30.000",
        "e2e_us": "31.500",
        "mode": "graph",
        "cov": "0.0200",
        "err_ratio": "0.01",
        "cos_dist": "0.001",
        "status": rc.OK,
        "reason": "",
    }
    failed = rc.report_row(row, lost)
    assert (failed["e2e_us"], failed["plan"], failed["status"]) == ("", "", rc.ERROR)
    text = rc.summary([line, failed, rc.report_row(skipped, None)])
    assert "3 rows: 1 error, 1 ok, 1 unused" in text
    assert "plan (a8w8_ptok, row exact): the plan" in text
    assert "reason: worker died (exit code 9)" in text
    columns = ("gfx", "cu_num", *convert.KEY_FIELDS)
    values = dict(zip(tuned_plans.KEY_COLUMNS, keys))
    assert text[-3:] == [
        ",".join(columns),
        ",".join(values[c] for c in columns),
        ",".join(values[c] for c in columns),
    ]
    tuned_again = dict(zip(columns, text[-1].split(",")))
    assert convert.problem_of(tuned_again, "gfx950", 256) == _ptok()


def test_run_config_reads_the_named_tables_alone(tmp_path, monkeypatch):
    import csv
    import os

    from aiter.moev2 import envs
    from aiter.moev2.dispatch import resolver as res
    from aiter.moev2.dispatch import tuned_plans
    from aiter.moev2.tuning import cli, search
    from aiter.moev2.tuning import run_config as rc

    _use_tables(monkeypatch)
    assert rc.lookup(_ptok()) == "none"
    _, plain = rc.dispatched(_ptok())
    assert plain.plan.source == "default"
    asm_gelu = {
        "token": "256",
        "act_type": "ActivationType.Gelu",
        "kernelName1": "_ZN5aiter45fmoe_bf16_pertokenFp8_g1u1_vs_silu_1tg_32x256E",
        "kernelName2": "",
        "run_1stage": "1",
    }
    table = _legacy_table(tmp_path / "t.csv", [{}, {"token": "32768"}, asm_gelu])
    with rc.replace_tables([str(table)]):
        assert envs.tuned_table() == ((os.path.abspath(table),), "replace")
        assert rc.lookup(_ptok()) == "exact"
        assert rc.lookup(_ptok(128)) == "none"
        assert rc.lookup(_ptok(131072)) == "at M=32768"
        assert rc.lookup(_ptok(256)) == "activation-agnostic at M=256"
        path, resolution = rc.dispatched(_ptok())
        assert path == "a8w8_ptok" and resolution.plan.source == "tuned"
        kernels = {str(c.params.get("kernel")) for c in resolution.plan.segments}
        assert {_PTOK_ROW["kernelName1"], _PTOK_ROW["kernelName2"]} <= kernels
    assert envs.AITER_MOEV2_TUNED_TABLE not in os.environ
    assert envs.tuned_table() == ((), None)
    assert rc.dispatched(_ptok())[1].plan == plain.plan
    winner = search.tune(_ptok(), "a8w8_ptok", _FakeMeasure())[0]
    plans = tmp_path / "plans.csv"
    with open(plans, "w", newline="") as f:
        writer = csv.DictWriter(f, tuned_plans.COLUMNS)
        writer.writeheader()
        keys = tuned_plans.key_values(_ptok())
        writer.writerow(cli._plan_row(keys, "a8w8_ptok", winner))
    with rc.replace_tables([str(plans)]):
        assert rc.lookup(_ptok()) == "tuner row"
        assert rc.dispatched(_ptok())[1].plan.source == "tuned"

    missing = rc.replace_tables([str(table), str(tmp_path / "missing.csv")])
    with pytest.raises(rc.TableError, match="missing.csv: no such file"), missing:
        pass
    monkeypatch.setenv("AITER_CONFIG_FMOE", str(tmp_path / "other.csv"))
    named = rc.replace_tables([str(table)])
    with pytest.raises(rc.TableError, match="AITER_CONFIG_FMOE set"), named:
        pass
    assert envs.AITER_MOEV2_TUNED_TABLE not in os.environ
    monkeypatch.delenv("AITER_CONFIG_FMOE")
    _use_tables(monkeypatch, [table], mode="replace")
    named = rc.replace_tables([str(table)])
    with pytest.raises(rc.TableError, match="are both set"), named:
        pass
    _use_tables(monkeypatch)

    monkeypatch.setattr(rc, "paths_taking", lambda problem: [])
    assert rc.dispatched(_ptok()) == (None, "no registered path takes the key")
    monkeypatch.setattr(rc, "paths_taking", lambda problem: ["a8w8_ptok", "a4w4"])
    monkeypatch.setattr(
        res, "resolve", lambda p, segments: res.Resolution(None, declined="no")
    )
    assert rc.dispatched(_ptok()) == (None, "declined: a8w8_ptok: no; a4w4: no")


def test_run_config_counts_a_row_used_only_where_its_call_runs_it(
    tmp_path, monkeypatch
):
    """A named table's row is used only where the call runs the row's plan: not where
    the call's own facts resolve another plan (`executed`), nor where dispatch reads
    another row of the key (a clamped call's swiglu_limit row, `reads_row`)."""
    from types import SimpleNamespace

    from aiter.moev2 import api
    from aiter.moev2.dispatch import tuned_table
    from aiter.moev2.tuning import run_config as rc

    _use_tables(monkeypatch)
    table = _legacy_table(tmp_path / "t.csv", [{}])
    with rc.replace_tables([str(table)]):
        key = rc.dispatched(_ptok())
        assert key[1].plan.source == "tuned" and rc.reads_row(_ptok())
        assert rc.uses_row(_ptok(), key, key)
        default = rc.dispatched(_ptok(128))
        assert default[1].plan.source == "default"
        assert not rc.uses_row(_ptok(), key, default)
        assert not rc.uses_row(_ptok(), key, (key[0], None))
        assert not rc.uses_row(_ptok(), key, ("a4w4", key[1]))
        clamped = rc.with_swiglu_limit(_ptok(), 5.0)
        assert tuned_table.limit_tag(clamped) and rc.reads_row(clamped)
        limit_row = tuned_table.Found(cells=dict(_PTOK_ROW), tier=64, exact=True)
        monkeypatch.setattr(tuned_table, "limit_lookup", lambda problem: limit_row)
        assert not rc.reads_row(clamped)
        assert rc.reads_row(_ptok())

    seen = []
    declines = SimpleNamespace(name="p1", resolve=lambda call: seen.append(call))
    runs = SimpleNamespace(name="p2", resolve=lambda call: "resolution")
    unresolved = SimpleNamespace(name="p0", resolve=None)
    call = {"hidden_states": 1, "w1": 2, "w2": 3, "topk_weight": 4, "topk_ids": 5}
    monkeypatch.setattr(
        api, "claiming_paths", lambda call: iter([(declines, call), (runs, call)])
    )
    assert rc.executed(call) == ("p2", "resolution")
    assert seen[0]["activation"] == ActivationType.Silu and seen[0]["w1"] == 2
    monkeypatch.setattr(api, "claiming_paths", lambda call: iter([(declines, call)]))
    assert rc.executed(call) == (None, None)
    monkeypatch.setattr(api, "claiming_paths", lambda call: iter([(unresolved, call)]))
    assert rc.executed(call) == ("p0", None)


def test_run_config_workers_report_failures_and_restart_on_a_lost_device(
    monkeypatch,
):
    from aiter.moev2.tuning import inputs as tin
    from aiter.moev2.tuning import run_config as rc
    from aiter.moev2.tuning.pool import Restart

    def unsupported(measured, task):
        measured.path = "a8w8_ptok"
        raise tin.Unsupported("no input builder for g1u0")

    def crash(measured, task):
        raise RuntimeError("HIP error")

    monkeypatch.setattr(rc, "device_usable", lambda: True)
    monkeypatch.setattr(rc, "_measure", unsupported)
    got = rc.run(rc.Timed(_ptok()))
    assert got.path == "a8w8_ptok"
    assert got.reason == "unsupported: no input builder for g1u0"
    monkeypatch.setattr(rc, "_measure", crash)
    assert rc.run(rc.Timed(_ptok())).reason == "RuntimeError: HIP error"
    monkeypatch.setattr(rc, "device_usable", lambda: False)
    with pytest.raises(Restart) as raised:
        rc.run(rc.Timed(_ptok()))
    assert raised.value.result.reason == "RuntimeError: HIP error (device unusable)"
    monkeypatch.setattr(rc, "_measure", lambda measured, task: None)
    assert rc.run(rc.Timed(_ptok())).ok


def test_the_cli_runs_config_in_workers_and_writes_its_report(
    tmp_path, monkeypatch, capsys
):
    import csv
    import os

    from aiter.jit.utils import chip_info
    from aiter.moev2 import envs
    from aiter.moev2.tuning import cli
    from aiter.moev2.tuning import measure as tm
    from aiter.moev2.tuning import run_config as rc

    seen = []

    class NoPool:
        def __init__(self, handler, devices, timeout):
            assert handler is rc.run and devices == ["1"] and timeout == 60.0
            self.table = os.environ.get(envs.AITER_MOEV2_TUNED_TABLE)
            self.mode = os.environ.get(envs.AITER_MOEV2_TUNED_TABLE_MODE)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, tasks):
            seen.append((self.table, self.mode, tasks))
            timing = tm.Timing(31.5, 0.02, 50, "eager")
            for i, _ in enumerate(tasks):
                yield i, rc.Measured("a8w8_ptok", "p", "exact", True, "", timing)

    monkeypatch.setattr(rc, "Pool", NoPool)
    monkeypatch.setattr(chip_info, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(chip_info, "get_cu_num", lambda: 256)
    _use_tables(monkeypatch)
    table = _legacy_table(tmp_path / "t.csv", [{}, {"kernelName1": "other"}])
    report = tmp_path / "out" / "report.csv"
    argv = ["-o", str(report), "--devices", "1", "--timeout", "60"]
    argv += ["--mode", "eager", "--iters", "7", "--err-ratio", "0.2"]
    assert cli.main(["--run-config", str(table), *argv]) == 1
    timed = rc.Timed(_ptok(), "eager", 7, 3, 0, 0.2, tm.COS_TOL)
    assert seen == [(os.path.abspath(table), "replace", [timed])]
    assert envs.AITER_MOEV2_TUNED_TABLE not in os.environ
    with open(report, newline="") as f:
        reader = csv.DictReader(f)
        lines = list(reader)
    assert reader.fieldnames == list(rc.REPORT_COLUMNS)
    assert [(r["status"], r["e2e_us"]) for r in lines] == [
        (rc.OK, "31.500"),
        (rc.UNUSED, ""),
    ]
    assert "2 rows: 1 ok, 1 unused" in capsys.readouterr().out
    # Without a table: the input's keys, with the tables dispatch reads.
    one = _legacy_table(tmp_path / "one.csv", [{}])
    assert cli.main([str(one), "--run-config", *argv]) == 0
    assert seen[-1] == (None, None, [timed])
    for wrong in (
        [str(one), "--run-config", str(table)],
        ["--run-config"],
        ["--run-config", str(table), "--comm-fused"],
        ["--run-config", str(tmp_path / "missing.csv")],
        [str(one)],
    ):
        with pytest.raises(SystemExit):
            cli.main(wrong)


def test_a_plan_file_row_cut_short_raises_naming_its_line():
    from aiter.moev2.dispatch import tuned_plans

    header = ",".join(tuned_plans.COLUMNS)
    with pytest.raises(
        ValueError, match="plans.csv: the row ending on line 2 does not"
    ):
        tuned_plans.read_rows(f"{header}\n64,4096\n", "plans.csv")


def _use_tables(monkeypatch, files=None, mode="override"):
    import os

    from aiter.moev2 import envs
    from aiter.moev2.dispatch import tuned

    if files is None:
        monkeypatch.delenv(envs.AITER_MOEV2_TUNED_TABLE, raising=False)
        monkeypatch.delenv(envs.AITER_MOEV2_TUNED_TABLE_MODE, raising=False)
    else:
        monkeypatch.setenv(
            envs.AITER_MOEV2_TUNED_TABLE, os.pathsep.join(map(str, files))
        )
        monkeypatch.setenv(envs.AITER_MOEV2_TUNED_TABLE_MODE, mode)
    tuned.clear_cache()


def test_the_table_digest_is_of_what_the_process_read(tmp_path, monkeypatch):
    import csv

    from aiter.moev2.dispatch import tuned, tuned_plans, tuned_table
    from aiter.moev2.tuning import cli, search

    _use_tables(monkeypatch)
    shipped = tuned_table.digest()
    problem = _ptok()
    winner = search.tune(problem, "a8w8_ptok", _FakeMeasure())[0]
    plan_file = tmp_path / "plans.csv"
    with open(plan_file, "w", newline="") as f:
        writer = csv.DictWriter(f, tuned_plans.COLUMNS)
        writer.writeheader()
        writer.writerow(
            cli._plan_row(tuned_plans.key_values(problem), "a8w8_ptok", winner)
        )
    first = plan_file.read_bytes()
    _use_tables(monkeypatch, [plan_file])
    rows = tuned_table.lookup(problem).tuner
    assert rows == ((winner.structure, winner.candidates),)
    plan_file.write_text(",".join(tuned_plans.COLUMNS) + "\n")
    # The engine digests after resolving: the digest is of the read the rows came from.
    named = tuned_table.digest()
    assert named != shipped
    assert tuned_table.lookup(problem).tuner == rows
    tuned.clear_cache()
    assert tuned_table.digest() not in (named, shipped)
    assert tuned_table.lookup(problem).tuner == ()
    (tmp_path / "same.csv").write_bytes(first)
    _use_tables(monkeypatch, [tmp_path / "same.csv"])
    assert tuned_table.digest() == named  # the content, not the path
    _use_tables(monkeypatch, [tmp_path / "same.csv"], mode="extend")
    assert tuned_table.digest() != named
    _use_tables(monkeypatch, [tmp_path / "same.csv"], mode="replace")
    replaced = tuned_table.digest()
    with monkeypatch.context() as m:
        m.setattr(tuned_table, "_shipped", lambda: (None, "other"))
        tuned.clear_cache()
        assert tuned_table.digest() == replaced  # replace reads no shipped table
        legacy = tmp_path / "legacy_tuned_fmoe.csv"
        legacy.write_text("comm_fused_configs\n")
        m.setattr(tuned_table, "shipped_sources", lambda: ([legacy], None))
        tuned.clear_cache()
        assert tuned_table.digest() == replaced  # nor legacy's
    plan_file.write_bytes(b"\xff\xfe")
    _use_tables(monkeypatch, [plan_file])
    with pytest.raises(ValueError):
        tuned_table.digest()
    with pytest.raises(ValueError):
        tuned_table.lookup(problem)
    _use_tables(monkeypatch, [tmp_path / "missing.csv"])
    with pytest.raises(FileNotFoundError):
        tuned_table.digest()
    with pytest.raises(FileNotFoundError):
        tuned_table.lookup(problem)
    _use_tables(monkeypatch)


def test_the_plan_file_round_trips_and_resolve_reads_it_only_when_named(
    tmp_path, monkeypatch
):
    import csv
    import logging

    from aiter.moev2.dispatch import tuned_plans, tuned_table
    from aiter.moev2.tuning import cli, search

    problem = _ptok()
    outcomes = search.tune(problem, "a8w8_ptok", _FakeMeasure())
    plan_file = tmp_path / "plans.csv"
    with open(plan_file, "w", newline="") as f:
        writer = csv.DictWriter(f, tuned_plans.COLUMNS)
        writer.writeheader()
        keys = tuned_plans.key_values(problem)
        writer.writerow(cli._plan_row(keys, "a8w8_ptok", outcomes[0]))
    winner = outcomes[0]
    assert winner.rank == 1
    segments = _path_segments("a8w8_ptok")
    found, _ = tc.structures(problem, segments)
    structure = next(
        sc.structure
        for sc in found
        if tuple(s.name for s in sc.structure) == winner.structure
    )
    expected = resolver.build(problem, structure, winner.candidates).plan

    def resolved(path=None):
        _use_tables(monkeypatch, None if path is None else [path])
        return resolver.resolve(problem, segments)

    plain = resolved()
    assert tuned_table.lookup(problem) == tuned_table.Found()  # no shipped row
    named = resolved(plan_file)
    assert named.plan == expected
    lookups = []
    lookup = tuned_table.lookup
    monkeypatch.setattr(tuned_table, "lookup", lambda p: lookups.append(p) or lookup(p))
    assert resolved(plan_file).plan == expected and lookups == [problem]
    monkeypatch.setattr(tuned_table, "lookup", lookup)
    name = " | ".join(winner.structure)
    message = f"[fused_moe] moev2 tuned plan {name} for {problem.log_keys()}"
    assert named.logs == ((logging.INFO, message),)
    assert tuned_table.lookup(problem).tuner == ((winner.structure, winner.candidates),)
    assert tuned_table.lookup(_ptok(m=128)).tuner == ()
    monkeypatch.setenv("AITER_BYPASS_TUNE_CONFIG", "1")
    assert resolved(plan_file).plan == resolved().plan
    monkeypatch.delenv("AITER_BYPASS_TUNE_CONFIG")

    def rewritten(rows):
        with open(plan_file, "w", newline="") as f:
            writer = csv.DictWriter(f, tuned_plans.COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        return resolved(plan_file)

    with open(plan_file, newline="") as f:
        rows = list(csv.DictReader(f))
    other_path = {**rows[0], "path": "other", "structure": "sort | no.such_segment"}
    both = rewritten([other_path, *rows])
    assert both.plan == expected
    assert both.logs[0][0] == logging.WARNING and both.logs[1] == named.logs[0]
    assert "not used: the structure is not feasible here" in both.logs[0][1]
    fallback = rewritten([other_path])
    assert fallback.plan == plain.plan
    assert fallback.logs[0] == both.logs[0]

    ep = ParallelSpec("ep", 2, "a2a", "flydsl", 64, 16)
    tail = TailSpec("add_rmsnorm_quant", "rms", 1e-6, ScaleSpec(dtypes.bf16))
    rewritten(rows)
    assert tuned_table.lookup(problem).tuner
    assert tuned_table.lookup(dataclasses.replace(problem, parallel=ep)).tuner == ()
    assert tuned_table.lookup(dataclasses.replace(problem, tail=tail)).tuner == ()
    with pytest.raises(ValueError, match="two rows for"):
        rewritten([rows[0], rows[0]])
    with open(plan_file, "w", newline="") as f:
        writer = csv.DictWriter(f, cli.LOG_COLUMNS)
        writer.writeheader()
        writer.writerows(cli._log_row(keys, "a8w8_ptok", o) for o in outcomes)
    with pytest.raises(ValueError, match="columns a v2 plan file does not .rank, cov"):
        resolved(plan_file)
    with pytest.raises(FileNotFoundError):
        resolved(tmp_path / "missing.csv")
    resolved()


def test_the_cli_reads_keys_as_the_legacy_tuner_writes_them(tmp_path):
    from aiter.moev2.dispatch import tuned_table
    from aiter.moev2.tuning import cli

    untuned = tmp_path / "untuned.csv"
    untuned.write_text(
        "token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,q_dtype_w,"
        "q_type,use_g1u1,doweight_stage1\n"
        "64,4096,1024,32,4,ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fn,"
        "torch.float8_e4m3fn,QuantType.per_Token,1,0\n"
        "64,4096,1024,32,4,ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fn,"
        "torch.float8_e4m3fn,QuantType.per_Token,1,0\n"
    )
    tuned_csv = tmp_path / "tuned.csv"
    tuned_csv.write_text(
        "gfx,cu_num,token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,"
        "q_dtype_w,q_type,use_g1u1,doweight_stage1,kernelName1\n"
        "gfx950,256,128,4096,1024,32,4,ActivationType.Silu,torch.bfloat16,"
        "torch.float8_e4m3fn,torch.float8_e4m3fn,QuantType.per_Token,1,0,x\n"
        "gfx942,304,128,4096,1024,32,4,ActivationType.Silu,torch.bfloat16,"
        "torch.float8_e4m3fnuz,torch.float8_e4m3fnuz,QuantType.per_Token,1,0,x\n"
    )
    lines = []
    keys = cli.read_keys([untuned, tuned_csv], "gfx950", 256, log=lines.append)
    assert [p for _, p in keys] == [_ptok(), _ptok(m=128)]
    assert lines == ["skipped 1 rows of another gfx or CU count"]
    assert cli.paths_taking(_ptok()) == ["a8w8_ptok"]

    values = ("64", "7168", "384", "385", "7", "ActivationType.Silu")
    values += ("torch.bfloat16", "torch.float8_e4m3fn", "torch.float4_e2m1fn_x2")
    values += ("QuantType.per_1x32", "1", "0")
    row = dict(zip(convert.KEY_FIELDS, values))
    dsv4 = cli.problem_of(row, "gfx950", 256, fhmoe_table="t.csv")
    assert dsv4.gate_mode.value == "interleave"
    assert dsv4.shared is not None
    assert dsv4.extras["tuned_table"] == tuned_table.FHMOE_TABLE
    assert cli.paths_taking(dsv4) == ["fhmoe"]
    fp8_table = tmp_path / "fhmoe.csv"
    fp8_table.write_text(
        "model_dim,inter_dim,expert,topk,shared_expert_id,act_type,dtype,q_dtype_a,"
        "q_dtype_w,q_type,use_g1u1,doweight_stage1,hidden_pad,intermediate_pad,"
        "gate_mode\n"
        "6144,256,257,9,256,ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fn,"
        "torch.float8_e4m3fn,QuantType.per_1x32,1,0,0,0,GateMode.INTERLEAVE\n"
    )
    mxfp8 = dict(row, q_dtype_w="torch.float8_e4m3fn")
    main_table = cli.problem_of(mxfp8, "gfx950", 256, fhmoe_table=str(fp8_table))
    assert main_table.shared is not None and "tuned_table" not in main_table.extras
    assert cli.paths_taking(main_table) == ["fhmoe"]
    declared = dict(mxfp8, model_dim="6144", inter_dim="256", expert="257", topk="9")
    dedicated = cli.problem_of(declared, "gfx950", 256, fhmoe_table=str(fp8_table))
    assert dedicated.extras["tuned_table"] == tuned_table.FHMOE_TABLE
    with pytest.raises(ValueError, match="partially matches"):
        cli.problem_of(
            dict(declared, gate_mode="GateMode.SEPARATED"),
            "gfx950",
            256,
            fhmoe_table=str(fp8_table),
        )

    blank = tmp_path / "blank.csv"
    blank.write_text(
        "gfx,cu_num," + ",".join(convert.KEY_FIELDS) + "\n"
        ",,64,4096,1024,32,4,ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fn,"
        "torch.float8_e4m3fn,QuantType.per_Token,1,0\n"
    )
    assert [p for _, p in cli.read_keys([blank], "gfx950", 256)] == [_ptok()]
