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
import json
import os
import pathlib
import subprocess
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
    # args[11]: the token count, args[14]: the sort-block count
    return launched, exe, (0,) * 11 + (64, 0, 0, 8, 0)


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


def test_a_call_with_more_sort_blocks_than_the_workspace_is_not_held(
    hooks_on_fake_launches,
):
    """The workspace has one counter pair per sort block, MAX_BLOCKS of them."""
    from aiter.ops.flydsl import moe_kernels as mk
    from aiter.ops.flydsl.kernels import moe_fused_s12 as s12

    launched, exe, args = hooks_on_fake_launches
    too_many = args[:14] + (s12.MAX_BLOCKS + 1,) + args[15:]
    mk._run_compiled(exe, too_many, stage2_is_flydsl=True)
    assert launched == [exe]
    at_limit = args[:14] + (s12.MAX_BLOCKS,) + args[15:]
    mk._run_compiled(exe, at_limit, stage2_is_flydsl=True)
    assert launched == [exe]  # held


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


# Shipped gfx950 rows (256 CUs): (gpu_differential case, family of the stage-2 kernel the
# row runs, launches the switch makes per call, output bitwise equal to the switch off).
_GPU_CASES = [
    # dsv4_fp8fp4_tuned_fmoe.csv: FlyDSL `_fp8` stage 1, Opus stage 2 (the review's
    # repro). The switch must leave it alone.
    pytest.param(
        (64, 7168, 384, 384, 6, "Silu", False, "bf16", False, "fp4", {"q_a": "fp8"}),
        "opus",
        {},
        False,
        id="opus_stage2",
    ),
    # dsv4_fp8fp4_tuned_fmoe.csv: FlyDSL v2-layout reduce stage 2, but a tile_n 64 stage
    # 1 (128 threads): not held.
    pytest.param(
        (8, 7168, 384, 384, 6, "Silu", False, "bf16", False, "fp4", {"q_a": "fp8"}),
        "flydsl",
        {},
        True,
        id="stage1_128_threads",
    ),
    # dsv41_fp8_tuned_fmoe.csv: FlyDSL v2-layout reduce stage 2: one `fused_v2` launch.
    pytest.param(
        (8, 5120, 640, 384, 6, "Silu", False, "bf16", False, "fp4", {"q_a": "fp8"}),
        "flydsl",
        {"fused_v2": 1},
        True,
        id="fused_v2",
    ),
    # dsv4_fp8fp4_tuned_fmoe.csv: mixed FlyDSL reduce stage 2: one `fused` launch.
    pytest.param(
        (64, 7168, 3072, 24, 6, "Silu", False, "bf16", False, "fp4", {"q_a": "fp8"}),
        "flydsl",
        {"fused": 1},
        True,
        id="fused",
    ),
    # dsv41_fp8fp4_tuned_fmoe.csv: mixed FlyDSL atomic stage 2, which does not fuse:
    # stage 1 is held, then launched before it.
    pytest.param(
        (64, 5120, 2304, 16, 3, "Silu", False, "bf16", False, "fp4", {"q_a": "fp8"}),
        "flydsl",
        {"unfused": 1},
        False,
        id="held_then_launched_first",
    ),
]


def _switch_launches_on_cpu(monkeypatch, case):
    """Legacy `fused_moe_2stages` for `case` on a simulated gfx950 with 256 CUs (the
    shipped tables) and CPU tensors, with the switch installed: the real dispatch, stage
    wrappers, kernel builders and hooks, but every launch recorded instead of run.
    Returns (the switch's launches, the stage-2 kernel name)."""
    import dataclasses

    from moe_dispatch import arch_sim

    import aiter.fused_moe as fm
    from aiter import ActivationType, QuantType, dtypes
    from aiter.ops.flydsl import moe_kernels as mk
    from aiter.ops.flydsl.kernels import moe_fused_s12 as s12
    from aiter.ops.flydsl.kernels import mxmoe_dispatcher as mxd

    tok, md, inter, E, topk = case[:5]
    # restored after the test
    monkeypatch.setattr(mk, "_run_compiled", mk._run_compiled)
    monkeypatch.setattr(mxd, "run_compiled", mxd.run_compiled)
    monkeypatch.setattr(s12, "_orig_mk_run", lambda exe, args: None)
    monkeypatch.setattr(s12, "_orig_mxd_run", lambda launch, *args, **kw: None)
    monkeypatch.setattr(s12, "_dispatch", lambda launch, *args: None)
    monkeypatch.setattr(s12, "_build", lambda *a: "fused kernel")
    monkeypatch.setattr(s12, "_build_v2", lambda *a: "fused_v2 kernel")
    monkeypatch.setattr(
        s12, "_ready_workspace", lambda: torch.zeros(s12.WS_INTS, dtype=torch.int32)
    )
    monkeypatch.setattr(s12._tls, "pend", None, raising=False)
    # what the launch arguments and the v2 scratch buffers ask of a GPU
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda *a, **k: SimpleNamespace(cuda_stream=0)
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    s12.install()
    with arch_sim.simulated_arch("gfx950"):
        metadata = fm.get_2stage_cfgs(
            tok, md, inter, E, topk, dtypes.bf16, dtypes.fp8, dtypes.fp4x2,
            QuantType.per_1x32, True, ActivationType.Silu, False, 0, 0, True,
            opus_weights_shuffled=True, input_dtype=dtypes.bf16,
        )  # fmt: skip
        stage2 = metadata.stage2
        if not fm._stage2_is_flydsl(stage2, False):
            # a HIP stage 2 cannot run on CPU tensors; the switch does not see it either
            metadata = dataclasses.replace(
                metadata,
                stage2=functools.partial(lambda *a, **k: None, **stage2.keywords),
            )
        rows = (tok * topk + E * 32 + 31) // 32 * 32
        x8 = torch.zeros(tok, md, dtype=dtypes.fp8)
        w1 = torch.zeros(E, 2 * inter, md // 2, dtype=torch.uint8).view(dtypes.fp4x2)
        w2 = torch.zeros(E, md, inter // 2, dtype=torch.uint8).view(dtypes.fp4x2)
        ids = torch.zeros(rows, dtype=torch.int32)
        before = s12.stats()
        fm.fused_moe_2stages(
            x8, w1, w2, topk, ids, torch.zeros(rows), torch.zeros(rows // 32,
            dtype=torch.int32), torch.tensor([tok * topk, tok], dtype=torch.int32),
            torch.empty(tok, md, dtype=dtypes.bf16), True, 32,
            quant_type=QuantType.per_1x32, q_dtype_a=dtypes.fp8, q_dtype_w=dtypes.fp4x2,
            w1_scale=torch.zeros(E * 2 * inter, md // 32, dtype=torch.uint8),
            w2_scale=torch.zeros(E * md, inter // 32, dtype=torch.uint8),
            _metadata=metadata, prequantized_a1=x8,
            prequantized_a1_scale=torch.zeros(rows, md // 32, dtype=torch.uint8).view(
                dtypes.fp8_e8m0
            ),
        )  # fmt: skip
        after = s12.stats()
    ran = {k: after[k] - before[k] for k in after if after[k] != before[k]}
    return ran, stage2.keywords["kernelName"]


@pytest.mark.parametrize("case,family,launches,exact", _GPU_CASES)
def test_the_gpu_rows_make_the_launches_the_gpu_test_expects(
    monkeypatch, case, family, launches, exact
):
    """On CPU, before a GPU slot: each GPU row picks the stage 2 it is there for, and the
    switch holds, fuses or launches first exactly as the GPU test counts. A stage 1 of
    fewer than 256 threads (tile_n 64 with one K wave) is never held: the fused kernel
    runs 256."""
    ran, kernel2 = _switch_launches_on_cpu(monkeypatch, case)
    assert kernel2.split("_")[0] == family
    assert ran == launches


def test_g2_key_names_the_v2_stage2_build_arguments(monkeypatch):
    """`_build_v2` rebuilds the v2-layout stage 2 from its `get_g2` cache key, read
    by the names in `G2_KEY`: they must be the build's arguments, in key order."""
    from aiter.ops.flydsl.kernels import moe_fused_s12 as s12
    from aiter.ops.flydsl.kernels import mxmoe_dispatcher as mxd

    built = {}
    monkeypatch.setattr(mxd, "G2_CACHE", {})
    monkeypatch.setattr(
        mxd, "compile_gemm2_a4w4_port", lambda **kw: built.update(kw) or "launch"
    )
    monkeypatch.setattr(mxd, "bind_aot", lambda launch, *args: launch)
    mxd.get_g2(32, 256, 256, True, 8192, "reduce", 640, "fp8", topk=7, SBM=32)
    (key,) = mxd.G2_CACHE
    assert dict(zip(s12.G2_KEY, key, strict=True)) == built


def test_a_stage1_body_reading_the_launch_grid_is_not_fused():
    """Inside the fused kernel the launch grid is the fused one, so a stage-1 body
    that reads `gpu.grid_dim` there would remap its tiles wrong: its build fails.
    Block ids read through the hooks still work."""
    import flydsl.expr as fx
    from flydsl.expr import gpu

    from aiter.ops.flydsl.kernels import mixed_moe_gemm_2stage_common as C
    from aiter.ops.flydsl.kernels import moe_fused_s12 as s12

    for read in (lambda: gpu.grid_dim.x, lambda: fx.grid_dim.y):
        with pytest.raises(RuntimeError, match="launch grid inside the fused kernel"):
            s12._emit_body(read, {})
        assert not C._FUSED_S12_HOOKS
    seen = []
    s12._emit_body(lambda: seen.append(C._block_id("y")), {"bid": {"x": 1, "y": 3}})
    assert seen == [3] and not C._FUSED_S12_HOOKS


def test_the_fused_kernel_sets_its_trace_hooks_in_one_place():
    """Every body traced into the fused kernel goes through `_emit_body`, which
    clears the hooks in a `finally`: a trace that raises leaves none set."""
    import inspect

    from aiter.ops.flydsl.kernels import moe_fused_s12 as s12

    assert inspect.getsource(s12).count("_FUSED_S12_HOOKS.update(") == 1


def _fake_builds(monkeypatch, sort_block_m):
    """A fusable stage-1 build, a mixed stage-2 build and a v2-layout stage-2 launch,
    all with sort blocks of `sort_block_m` rows."""
    from aiter.ops.flydsl.kernels import mixed_moe_gemm_2stage_common as C
    from aiter.ops.flydsl.kernels import moe_fused_s12 as s12
    from aiter.ops.flydsl.kernels import mxmoe_dispatcher as mxd

    s1, s1_v2, s2, launch2 = (SimpleNamespace() for _ in range(4))
    m1 = {
        "grid": None,
        "need_fp8": True,
        "k_batch": 1,
        "persist_m": 1,
        "heterogeneous_b": False,
        "total_threads": 256,
        "v2_output_layout": False,
        "sort_block_m": sort_block_m,
    }
    m2 = {
        "tile_n": 256,
        "heterogeneous_b": False,
        "persistent": False,
        "persist_m": 1,
        "accumulate": False,
        "sort_block_m": sort_block_m,
        "tile_m": sort_block_m,
    }
    built = {id(s1): m1, id(s1_v2): {**m1, "v2_output_layout": True}, id(s2): m2}
    monkeypatch.setattr(C, "_FUSED_S12_BUILT", built)
    k2 = dict.fromkeys(s12.G2_KEY, False)
    k2.update(epilog="reduce", a_dtype="fp8", out_dtype="bf16")
    k2.update(BM=sort_block_m, SBM=sort_block_m)
    monkeypatch.setattr(mxd, "G2_CACHE", {tuple(k2[n] for n in s12.G2_KEY): launch2})
    return s1, s1_v2, s2, launch2


@pytest.mark.parametrize("sort_block_m,fused", [(16, False), (32, True), (64, True)])
def test_only_sort_blocks_of_32_rows_or_more_are_fused(
    monkeypatch, sort_block_m, fused
):
    """Stage 1 stores the sorted e8m0 scales of rows r and r + 16 in adjacent bytes:
    two 16-row sort blocks share each scale cache line, and a stage-2 tile of one
    block could cache the other block's scales before they are written."""
    from aiter.ops.flydsl.kernels import moe_fused_s12 as s12

    s1, s1_v2, s2, launch2 = _fake_builds(monkeypatch, sort_block_m)
    assert bool(s12.fusable(s1, s2)) is fused
    assert bool(s12.fusable_v2(s1_v2, launch2)) is fused


def test_each_stream_has_its_own_workspace(monkeypatch):
    """Fused launches in flight on two streams must not share counters."""
    from aiter.ops.flydsl.kernels import moe_fused_s12 as s12

    stream = SimpleNamespace(cuda_stream=1)
    zeros = torch.zeros
    monkeypatch.setattr(s12, "_ws", {})
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: zeros(*a, dtype=k["dtype"]))
    first = s12._ready_workspace()
    assert s12._ready_workspace() is first
    stream = SimpleNamespace(cuda_stream=2)
    second = s12._ready_workspace()
    assert second is not first
    second[s12.ERR_OFF // 4] = 1
    first[0] = 1
    stream = SimpleNamespace(cuda_stream=1)
    # errors() and counters_clean() cover every stream's workspace of the device
    assert s12.errors() == 1 and not s12.counters_clean()


def test_a_get_g2_key_of_another_length_fails_loudly(monkeypatch):
    """`fusable_v2` reads `get_g2`'s key by the names in `G2_KEY`: a key with a field
    more or less must fail, not be misread."""
    from aiter.ops.flydsl.kernels import moe_fused_s12 as s12
    from aiter.ops.flydsl.kernels import mxmoe_dispatcher as mxd

    _s1, s1_v2, _s2, launch2 = _fake_builds(monkeypatch, 32)
    ((key, _),) = mxd.G2_CACHE.items()
    monkeypatch.setattr(mxd, "G2_CACHE", {key + (False,): launch2})
    with pytest.raises(ValueError):
        s12.fusable_v2(s1_v2, launch2)


@pytest.mark.parametrize("mode", ["off", "a8w4"])
@pytest.mark.parametrize("case,family,launches,exact", _GPU_CASES)
def test_switch_on_gives_the_switch_off_output(
    monkeypatch, mode, case, family, launches, exact
):
    """Three calls each way, as in the review's repro: holding the Opus row's stage 1
    made calls 1 and 3 read an intermediate stage 1 had not written yet (relative L2
    error about 1.0 against the switch off)."""
    from moe_dispatch import gpu_differential
    from moe_dispatch.differential import moev2_mode

    import aiter.fused_moe as fm

    _needs_gfx950_with_256_cus()
    from aiter.ops.flydsl.kernels import moe_fused_s12

    call = gpu_differential._make_call("a8w4", case)
    gpu_differential._clear_dispatch_caches()
    bench = []
    monkeypatch.setattr(fm, "kernel_bench_callable", bench)
    with moev2_mode(mode):
        off = [fm.fused_moe(**call).clone() for _ in range(3)]
        before = moe_fused_s12.stats()
        with moe_fused_s12.enabled():
            on = [fm.fused_moe(**call).clone() for _ in range(3)]
        torch.cuda.synchronize()
        after = moe_fused_s12.stats()
    # no wait timed out, and the last stage-2 tile of each block reset its counters
    assert moe_fused_s12.errors() == 0 and moe_fused_s12.counters_clean()
    stage2 = [launch for name, launch in bench if name == "stage2"]
    assert {s.keywords["kernelName"].split("_")[0] for s in stage2} == {family}
    for got, want in zip(on, off):
        if exact:
            # no atomics in GEMM2: the fused output is the two-launch output
            assert torch.equal(got, want)
        else:
            torch.testing.assert_close(got, want, atol=1e-2, rtol=1.6e-2)
    ran = {k: after[k] - before[k] for k in after}
    assert ran == {k: 3 * launches.get(k, 0) for k in ran}


def _needs_gfx950_with_256_cus():
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    if get_gfx_runtime() != "gfx950":
        pytest.skip("the fused kernel is gfx950's")
    if get_cu_num() != 256:
        # The tuned lookup does not fall back across CU counts.
        pytest.skip("the shipped rows are tuned for gfx950 with 256 CUs")


# The child sets SPIN_MAX before the fused kernel is traced; FlyDSL caches a kernel by
# its IR, so the shorter wait stays in that process.
_TIMEOUT_CHILD = """
import sys

import torch

sys.path.insert(0, "tests")
from moe_dispatch import gpu_differential

import aiter.fused_moe as fm
from aiter.ops.flydsl.kernels import moe_fused_s12 as s12

s12.SPIN_MAX = 1 << 12
call = gpu_differential._make_call("a8w4", {case!r})
fm.fused_moe(**call)
with s12.enabled():
    s12.workspace()[0] = -(1 << 20)  # sort block 0 never becomes ready
    fm.fused_moe(**call)
    torch.cuda.synchronize()
print("CALL DONE", s12.errors(), s12.stats(), flush=True)
"""


def test_a_wait_that_times_out_stops_the_kernel():
    """A stage-2 tile whose sort block never becomes ready must not go on with an
    incomplete intermediate: the fused kernel traps, so the call fails loudly."""
    _needs_gfx950_with_256_cus()
    (case,) = [p.values[0] for p in _GPU_CASES if p.id == "fused_v2"]
    child = subprocess.run(
        [sys.executable, "-c", _TIMEOUT_CHILD.format(case=case)],
        cwd=pathlib.Path(__file__).resolve().parent.parent,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert child.returncode != 0 and "CALL DONE" not in child.stdout, (
        child.returncode,
        child.stdout[-2000:],
        child.stderr[-2000:],
    )


# A DeepSeek-V4.1-Flash TP4 verify row (FlyDSL `_fp8` stage 1, v2-layout reduce stage 2)
# for 257-512 tokens. Main's tuned rows at that bucket have an atomic stage 2, which
# does not fuse.
_TABLE_512 = (
    "gfx,cu_num,token,model_dim,inter_dim,expert,topk,act_type,dtype,q_dtype_a,"
    "q_dtype_w,q_type,use_g1u1,doweight_stage1,block_m,ksplit,us1,kernelName1,err1,us2,"
    "kernelName2,err2,us,run_1stage,xbf16,flat,tflops,bw,_tag\n"
    "gfx950,256,512,5120,640,385,7,ActivationType.Silu,torch.bfloat16,"
    "torch.float8_e4m3fn,torch.float4_e2m1fn_x2,QuantType.per_1x32,1,0,32,0,0,"
    "flydsl_moe1_afp8_wfp4_bf16_t32x128x256_w2_gui_fp8,0.0%,0,"
    "flydsl_moe2_layout_afp8_wfp4_bf16_t32x256x128_reduce_sbm32,0.0%,0,0,0,0,0,0,test\n"
)
_ROW_512_CHILD = """
import json
import sys

import torch

sys.path.insert(0, "tests")
from moe_dispatch import gpu_differential

import aiter.fused_moe as fm
from aiter.fused_moe import fused_topk
from aiter.ops.flydsl.kernels import moe_fused_s12 as s12


def launches(before):
    now = s12.stats()
    return {k: now[k] - before[k] for k in now if now[k] != before[k]}


case = (480, 5120, 640, 385, 7, "Silu", False, "bf16", False, "fp4", {"q_a": "fp8"})
call = gpu_differential._make_call("a8w4", case)
x, w, ids = call["hidden_states"], call["topk_weight"], call["topk_ids"]
res = {}
off = [fm.fused_moe(**call).clone() for _ in range(3)]
before = s12.stats()
with s12.enabled():
    on = [fm.fused_moe(**call).clone() for _ in range(3)]
torch.cuda.synchronize()
res["eager_launches"] = launches(before)
res["eager_equal"] = all(torch.equal(a, b) for a, b in zip(on, off))
res["eager_clean"] = s12.errors() == 0 and s12.counters_clean()
# capture as serving does: a warm-up call on the capture stream first
side, graph = torch.cuda.Stream(), torch.cuda.CUDAGraph()
with s12.enabled():
    with torch.cuda.stream(side):
        fm.fused_moe(**call)
    side.synchronize()
    before = s12.stats()
    with torch.cuda.graph(graph, stream=side):
        out = fm.fused_moe(**call)
    res["capture_launches"] = launches(before)
res["replays_equal"] = []
gen = torch.Generator(device="cuda").manual_seed(8658)
for _ in range(3):
    nx = torch.randn(x.shape, dtype=x.dtype, device="cuda", generator=gen)
    score = torch.randn((x.shape[0], 385), dtype=x.dtype, device="cuda", generator=gen)
    nw, nids = fused_topk(nx, score, 7, True)
    x.copy_(nx), w.copy_(nw), ids.copy_(nids)
    graph.replay()
    torch.cuda.synchronize()
    res["replays_equal"].append(torch.equal(out, fm.fused_moe(**call)))
res["graph_clean"] = s12.errors() == 0 and s12.counters_clean()
print("RESULT " + json.dumps(res), flush=True)
"""


def test_a_512_token_row_fuses_in_eager_calls_and_graph_replays(tmp_path):
    """At 257-512 tokens stage-2 tiles wait for stage 1. Eager calls and a CUDA graph
    with three replays on new routing each give the switch-off output bit for bit, and
    every counter is back to 0 with no timeout. The child reads its own tuned table."""
    _needs_gfx950_with_256_cus()
    table = tmp_path / "fused_512_tuned_fmoe.csv"
    table.write_text(_TABLE_512)
    child = subprocess.run(
        [sys.executable, "-c", _ROW_512_CHILD],
        cwd=pathlib.Path(__file__).resolve().parent.parent,
        env={**os.environ, "AITER_CONFIG_FMOE": str(table)},
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    assert "RESULT " in child.stdout, (child.stdout[-2000:], child.stderr[-2000:])
    assert json.loads(child.stdout.split("RESULT ")[-1]) == {
        "eager_launches": {"fused_v2": 3},
        "eager_equal": True,
        "eager_clean": True,
        "capture_launches": {"fused_v2": 1},
        "replays_equal": [True, True, True],
        "graph_clean": True,
    }
