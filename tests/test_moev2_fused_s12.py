# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""AITER_MOE_FUSED_S12 (aiter/ops/flydsl/kernels/moe_fused_s12.py) on legacy and v2.

The switch holds the FlyDSL stage-1 launch of a fused_moe call and launches it with
the call's stage-2 launch. It may hold it only where that stage 2 launches through
the two functions it hooks (`moe_kernels._run_compiled`,
`mxmoe_dispatcher.run_compiled`), and no held launch may outlive its call. The CPU
tests check the dispatch decision on legacy and v2 for each kind of stage 2, the
hold itself, and the end of a call that raises. The GPU test runs the switch on
against off with AITER_MOEV2=off and a8w4, on a row with an Opus stage 2 and on two
rows with a FlyDSL stage 2.

NOTE: part of the aiter.moev2 migration (under active development, not graduated).
Please coordinate changes with the moev2 owners (@qli88). See aiter/moev2/README.md.
"""

import functools
import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

_S1_NAME = "flydsl_moe1_afp8_wfp4_bf16_t32x64x256_w3_gui_fp8"
_S2_NAMES = {
    "flydsl": "flydsl_moe2_afp8_wfp4_bf16_t32x128x128_atomic",
    "flydsl_layout": "flydsl_moe2_layout_afp8_wfp4_bf16_t32x128x128_reduce_sbm32",
    "opus": "opus_moe2_afp8_wfp4_atomic_t32x128x256_sbm32_occ1_cache_b3_ws2",
}


class _Stop(Exception):
    pass


def _stage2(kind):
    """A stage 2 of `kind` as get_2stage_cfgs binds it (never called here)."""
    import aiter
    import aiter.fused_moe as fm

    if kind == "flydsl":
        return functools.partial(fm._flydsl_stage2_wrapper, kernelName=_S2_NAMES[kind])
    if kind == "flydsl_layout":
        return functools.partial(
            fm._flydsl_v2_stage2_wrapper, kernelName=_S2_NAMES[kind]
        )
    if kind == "opus":
        return functools.partial(
            fm._opus_a8w4.opus_a8w4_stage2_wrapper, kernelName=_S2_NAMES[kind]
        )
    if kind == "cktile":
        return functools.partial(fm.cktile_moe_stage2, n_pad_zeros=0, k_pad_zeros=0)
    return functools.partial(aiter.ck_moe_stage2_fwd, kernelName="")


def _legacy_call(stage1, stage2, replaced=False):
    """Legacy fused_moe_2stages on CPU tensors with `stage1` in place of the FlyDSL
    stage-1 wrapper; `replaced`: with a `_stage2_override`, as comm_fused passes."""
    import aiter.fused_moe as fm
    from aiter import QuantType
    from aiter.moev2.execute.metadata import MOEMetadata

    E, model_dim, inter_dim, token, topk = 2, 64, 32, 4, 2
    metadata = MOEMetadata(
        functools.partial(stage1, kernelName=_S1_NAME),
        stage2,
        32,
        0,
        fuse_quant="fp8",
        prequant=False,
    )
    ids = torch.zeros(64, dtype=torch.int32)
    return fm.fused_moe_2stages(
        torch.zeros(token, model_dim, dtype=torch.bfloat16),
        torch.zeros(E, 2 * inter_dim, model_dim, dtype=torch.bfloat16),
        torch.zeros(E, model_dim, inter_dim, dtype=torch.bfloat16),
        topk,
        ids,
        None,
        ids,
        torch.zeros(2, dtype=torch.int32),
        torch.empty(token, model_dim, dtype=torch.bfloat16),
        True,
        32,
        quant_type=QuantType.No,
        q_dtype_a=torch.bfloat16,
        _metadata=metadata,
        _stage2_override=(lambda **kwargs: None) if replaced else None,
    )


def _v2_stage1_args(stage2, replaced=False):
    """v2's per-call arguments of the FlyDSL stage 1; `replaced`: the plan's stage 2
    wraps the plan's own one (`local.with_stage2`, as comm_fused does)."""
    from aiter import QuantType
    from aiter.moev2.dispatch.ops import Op
    from aiter.moev2.dispatch.plan import SegmentChoice
    from aiter.moev2.execute.metadata import MOEMetadata
    from aiter.moev2.segments import mxfp4
    from aiter.moev2.segments.base import Params
    from aiter.moev2.segments.stage import ActivationArgs

    class _Call(dict):
        quant_type = QuantType.No

    gemm2 = SegmentChoice(
        mxfp4.FlydslLayoutGemm2(),
        Params(wraps="the plan's own stage 2") if replaced else Params(),
    )
    run = SimpleNamespace(
        stage1_func=mxfp4._flydsl_stage1_wrapper,
        c=_Call(swiglu_limit=None),
        metadata=MOEMetadata(
            functools.partial(mxfp4._flydsl_stage1_wrapper, kernelName=_S1_NAME),
            stage2,
            32,
            0,
        ),
        dtype=torch.bfloat16,
        plan=SimpleNamespace(starting=lambda op: gemm2 if op == Op.GEMM2 else None),
    )
    return mxfp4._FlydslStage1().stage1_args(
        run, ActivationArgs(None, None, None, None)
    )


# (stage 2 kind, stage 2 replaced, the call's stage 1 may be held)
_DECISIONS = [
    ("flydsl", False, True),
    ("flydsl_layout", False, True),
    ("opus", False, False),
    ("cktile", False, False),
    ("ck", False, False),
    ("flydsl_layout", True, False),
]


@pytest.mark.parametrize("kind,replaced,held", _DECISIONS)
def test_legacy_lets_only_a_flydsl_stage2_take_a_held_stage1(
    monkeypatch, kind, replaced, held
):
    """An Opus, CK or CK-Tile stage 2, or a replaced one, does not launch through the
    hooks: it would run before a held stage 1 and read an unwritten intermediate."""
    import aiter.fused_moe as fm

    seen = []

    def stage1(*args, **kwargs):
        seen.append(kwargs)
        raise _Stop

    monkeypatch.setattr(fm, "_flydsl_stage1_wrapper", stage1)
    with pytest.raises(_Stop):
        _legacy_call(stage1, _stage2(kind), replaced)
    assert seen[0].get("stage2_is_flydsl", False) is held


@pytest.mark.parametrize("kind,replaced,held", _DECISIONS)
def test_v2_mirrors_the_legacy_decision(kind, replaced, held):
    args = _v2_stage1_args(_stage2(kind), replaced)
    assert args.get("stage2_is_flydsl", False) is held


@pytest.fixture
def hooks_on_fake_launches(monkeypatch):
    """The switch installed over fake launches: returns (`launched`, the list of the
    launches the hooks pass on, held ones included when they run; a fusable stage-1
    `exe`; its launch arguments)."""
    from aiter.ops.flydsl import moe_kernels as mk
    from aiter.ops.flydsl.kernels import mixed_moe_gemm_2stage_common as C
    from aiter.ops.flydsl.kernels import moe_fused_s12 as s12
    from aiter.ops.flydsl.kernels import mxmoe_dispatcher as mxd

    launched = []
    # restored after the test
    monkeypatch.setattr(mk, "_run_compiled", mk._run_compiled)
    monkeypatch.setattr(mxd, "run_compiled", mxd.run_compiled)
    monkeypatch.setattr(s12, "_orig_mk_run", lambda exe, args: launched.append(exe))
    monkeypatch.setattr(
        s12, "_orig_mxd_run", lambda launch, *args, **kw: launched.append(launch)
    )
    exe = SimpleNamespace(name="stage1")
    meta = {
        "grid": None,
        "need_fp8": True,
        "k_batch": 1,
        "persist_m": 1,
        "heterogeneous_b": False,
        "total_threads": 256,
        "v2_output_layout": True,
    }
    monkeypatch.setattr(C, "_FUSED_S12_BUILT", {id(exe): meta})
    monkeypatch.setattr(s12._tls, "pend", None, raising=False)
    s12.install()
    # args[11]: the token count
    return launched, exe, (0,) * 11 + (64, 0)


def test_a_stage1_launch_is_not_held_without_a_flydsl_stage2(hooks_on_fake_launches):
    from aiter.ops.flydsl import moe_kernels as mk

    launched, exe, args = hooks_on_fake_launches
    mk._run_compiled(exe, args)
    assert launched == [exe]


def test_a_held_stage1_runs_before_a_stage2_it_cannot_fuse(hooks_on_fake_launches):
    from aiter.ops.flydsl import moe_kernels as mk
    from aiter.ops.flydsl.kernels import mxmoe_dispatcher as mxd

    launched, exe, args = hooks_on_fake_launches
    mk._run_compiled(exe, args, stage2_is_flydsl=True)
    assert launched == []
    stage2 = SimpleNamespace(name="stage2")
    mxd.run_compiled(stage2, 1, 2)
    assert launched == [exe, stage2]


def test_a_call_that_raises_drops_its_held_stage1(monkeypatch, hooks_on_fake_launches):
    """The held launch binds raw pointers to the call's buffers: after the call it must
    not run, at the next launch, into memory that may have been reused."""
    import aiter.fused_moe as fm
    from aiter.ops.flydsl import moe_kernels as mk

    launched, exe, args = hooks_on_fake_launches

    def stage1(*a, **kwargs):
        held = {"stage2_is_flydsl": True} if kwargs.get("stage2_is_flydsl") else {}
        mk._run_compiled(exe, args, **held)
        raise _Stop

    monkeypatch.setattr(fm, "_flydsl_stage1_wrapper", stage1)
    with pytest.raises(_Stop):
        _legacy_call(stage1, _stage2("flydsl_layout"))
    later = SimpleNamespace(name="a later launch")
    mk._run_compiled(later, args)
    assert launched == [later]


def test_a_v2_run_that_raises_drops_its_held_stage1(hooks_on_fake_launches):
    from aiter.moev2.dispatch.plan import SegmentChoice
    from aiter.moev2.execute import executor
    from aiter.moev2.execute.metadata import MOEMetadata
    from aiter.ops.flydsl import moe_kernels as mk

    launched, exe, args = hooks_on_fake_launches

    class _Holds:
        name = "holds"

        def check_call(self, run):
            pass

        def execute(self, run, params):
            mk._run_compiled(exe, args, stage2_is_flydsl=True)
            raise _Stop

    class _Call(dict):
        block_size_M = None

    plan = SimpleNamespace(segments=(SegmentChoice(_Holds()),), boundaries=())
    metadata = MOEMetadata(None, None, 32, 0)
    c = _Call(hidden_states=torch.zeros(4, 64, dtype=torch.bfloat16))
    with pytest.raises(_Stop):
        executor.run(c, metadata, plan, torch.bfloat16)
    later = SimpleNamespace(name="a later launch")
    mk._run_compiled(later, args)
    assert launched == [later]


# Shipped gfx950 rows (256 CUs): (gpu_differential case, kind of the stage 2 the row
# runs).
_GPU_CASES = [
    # dsv4_fp8fp4_tuned_fmoe.csv: FlyDSL `_fp8` stage 1, Opus stage 2 (the review's
    # repro). The switch must leave it alone.
    pytest.param(
        (64, 7168, 384, 384, 6, "Silu", False, "bf16", False, "fp4", {"q_a": "fp8"}),
        "opus",
        id="opus_stage2",
    ),
    # dsv4_fp8fp4_tuned_fmoe.csv: FlyDSL `_fp8` stage 1, FlyDSL v2-layout reduce
    # stage 2: one `fused_v2` launch per call.
    pytest.param(
        (8, 7168, 384, 384, 6, "Silu", False, "bf16", False, "fp4", {"q_a": "fp8"}),
        "flydsl_layout",
        id="flydsl_layout_stage2",
    ),
    # dsv41_fp8_tuned_fmoe.csv: FlyDSL `_fp8` stage 1, mixed FlyDSL atomic stage 2:
    # held, then launched before (or with) the stage 2.
    pytest.param(
        (16, 5120, 1152, 384, 6, "Silu", False, "bf16", False, "fp4", {"q_a": "fp8"}),
        "flydsl",
        id="flydsl_stage2",
    ),
]


@pytest.mark.parametrize("mode", ["off", "a8w4"])
@pytest.mark.parametrize("case,kind", _GPU_CASES)
def test_switch_on_gives_the_switch_off_output(monkeypatch, mode, case, kind):
    """Three calls each way, as in the review's repro: holding the Opus row's stage 1
    made calls 1 and 3 read an intermediate stage 1 had not written yet (relative L2
    error about 1.0 against the switch off)."""
    from moe_dispatch import gpu_differential
    from moe_dispatch.differential import moev2_mode

    import aiter.fused_moe as fm
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    if get_gfx_runtime() != "gfx950":
        pytest.skip("the fused kernel is gfx950's")
    if get_cu_num() != 256:
        # The tuned lookup does not fall back across CU counts.
        pytest.skip("the shipped rows are tuned for gfx950 with 256 CUs")
    from aiter.ops.flydsl.kernels import moe_fused_s12

    call = gpu_differential._make_call("a8w4", case)
    gpu_differential._clear_dispatch_caches()
    launches = []
    monkeypatch.setattr(fm, "kernel_bench_callable", launches)
    with moev2_mode(mode):
        off = [fm.fused_moe(**call).clone() for _ in range(3)]
        before = moe_fused_s12.stats()
        with moe_fused_s12.enabled():
            on = [fm.fused_moe(**call).clone() for _ in range(3)]
        torch.cuda.synchronize()
        after = moe_fused_s12.stats()
    stage2 = [launch for name, launch in launches if name == "stage2"]
    assert {s.keywords["kernelName"].split("_")[0] for s in stage2} == {
        "opus" if kind == "opus" else "flydsl"
    }
    for got, want in zip(on, off):
        if kind == "flydsl_layout":
            # the reduce epilog does not depend on the order of the GEMM2 atomics
            assert torch.equal(got, want)
        else:
            torch.testing.assert_close(got, want, atol=1e-2, rtol=1.6e-2)
    ran = {k: after[k] - before[k] for k in after}
    if kind == "opus":
        assert ran == {"fused": 0, "fused_v2": 0, "unfused": 0}
    elif kind == "flydsl_layout":
        assert ran == {"fused": 0, "fused_v2": 3, "unfused": 0}
    else:
        assert ran["fused"] + ran["unfused"] == 3 and ran["fused_v2"] == 0
