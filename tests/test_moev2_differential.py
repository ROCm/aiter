# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""aiter.moev2 against the legacy MoE code.

The CPU test compares dispatch plans and log lines on every snapshot key a v2 path
claims. The GPU test runs tests/moe_dispatch/gpu_differential.py for each registered
path: same kernels on the same inputs, same outputs and log lines as legacy (for
`comm_fused`, the TP8 tests/moe_dispatch/comm_fused_differential.py, on 8 GPUs; for
`mega_moe_tp`, the TP4 tests/moe_dispatch/mega_moe_tp_differential.py, on 4 gfx950 GPUs;
for `mega_moe_v2`, the EP8 tests/moe_dispatch/mega_moe_v2_differential.py, on 8 gfx950
GPUs; for `grouped_gfx1250`, the GPU test of tests/test_moev2_grouped_gfx1250.py, on
gfx1250). It runs only with AITER_MOEV2_GPU_DIFFERENTIAL=1, so CI (which runs this file)
skips it.

NOTE: part of the aiter.moev2 migration (under active development, not graduated).
Please coordinate changes with the moev2 owners (@qli88). See aiter/moev2/README.md.

Golden snapshots: after an intended change to legacy MoE dispatch, run
`python tests/moe_dispatch/snapshot.py --update` and paste the changes it prints into
the PR.
"""

import json
import os
import pathlib
import subprocess
import sys
from functools import partial
from types import SimpleNamespace

import pytest

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))


def test_whole_graph_launches_are_compared_without_a_stage1_record(monkeypatch):
    import torch
    from moe_dispatch import record
    from moe_dispatch.differential import compare_launches

    import aiter.fused_moe_registry as registry
    from aiter.fused_moe_registry import FusedMoeRequest

    def whole_graph(request, config):
        assert config == "unit_config"
        return request.hidden_states

    def request():
        return FusedMoeRequest(
            hidden_states=torch.ones(1, 2),
            w1=torch.ones(1, 2, 2),
            w2=torch.ones(1, 2, 2),
            topk_weight=torch.ones(1, 1),
            topk_ids=torch.zeros(1, 1, dtype=torch.int32),
        )

    legacy_request, v2_request = request(), request()
    monkeypatch.setitem(registry._IMPLEMENTATIONS, "differential_test", whole_graph)
    kernel_name = registry.make_fused_moe_impl_kernel_name(
        "differential_test", "unit_config"
    )
    legacy_impl = registry.resolve_fused_moe_impl(kernel_name)
    v2_impl = registry.resolve_fused_moe_impl(kernel_name)
    binding = record.normalize(legacy_impl)
    assert binding["config"] == "unit_config"
    assert binding["implementation"].endswith(".<locals>.whole_graph")
    call = {"topk_ids": legacy_request.topk_ids, "expert_mask": None}
    problems = compare_launches(
        [("whole_graph", partial(legacy_impl, legacy_request))],
        [("whole_graph", partial(v2_impl, v2_request))],
        call,
        torch.empty(1, 2),
        torch.empty(1, 2),
    )
    assert not problems


def test_whole_graph_recording_matches_legacy(monkeypatch):
    """v2 runs and records its whole-graph launch under `hooks.run_on_v2`; legacy records
    `partial(full_impl, request)`. The comparison sees through the marker, and the
    recorded launch keeps it when a benchmark replays it."""
    import dataclasses

    import torch
    from moe_dispatch.differential import compare_launches

    import aiter.fused_moe_registry as registry
    from aiter.moev2 import hooks
    from aiter.moev2.segments.full_impl import FullImpl

    on_v2 = []

    def whole_graph(request, config):
        on_v2.append(hooks.on_v2())
        return request.hidden_states

    monkeypatch.setitem(registry._IMPLEMENTATIONS, "differential_test", whole_graph)
    impl = registry.resolve_fused_moe_impl(
        registry.make_fused_moe_impl_kernel_name("differential_test", "unit_config")
    )

    class Call(dict):
        activation = quant_type = gate_mode = None
        dtype = torch.bfloat16

        def __missing__(self, key):
            return None

    call = Call(
        hidden_states=torch.ones(1, 2),
        w1=torch.ones(1, 2, 2),
        w2=torch.ones(1, 2, 2),
        topk_weight=torch.ones(1, 1),
        topk_ids=torch.zeros(1, 1, dtype=torch.int32),
    )
    metadata = SimpleNamespace(full_impl=impl, ksplit=0)
    run = SimpleNamespace(
        c=call,
        metadata=metadata,
        token_num=1,
        block_size_M=None,
        q_dtype_a=None,
        values={},
    )
    with hooks.set_kernel_bench_callable() as v2:
        FullImpl().execute(run, None)
    (_, launch), request = v2[0], v2[0][1].args[1]
    launch()
    assert on_v2 == [True, True] and not hooks.on_v2()
    legacy_request = dataclasses.replace(
        request,
        **{
            f.name: getattr(request, f.name).clone()
            for f in dataclasses.fields(request)
            if isinstance(getattr(request, f.name), torch.Tensor)
        },
    )
    legacy = [("whole_graph", partial(impl, legacy_request))]
    out = torch.empty(1, 2)
    assert not compare_launches(legacy, v2, call, out, out)


@pytest.mark.parametrize(
    "activation, limit",
    [("Swiglu", limit) for limit in (None, 0.0, 7.0, 5.0, float("inf"))]
    + [("Silu", limit) for limit in (None, 0.0, 5.0, float("inf"))],
)
def test_a_whole_graph_request_keeps_the_compiles_legacy_builds(
    monkeypatch, activation, limit
):
    """v2 hands its kernels a Swiglu's 7.0 for the caller's None, but the gfx942 whole
    graph keys its compiles on the value and AOT prebuilds None: the request carries
    the caller's compile key (None for an explicit 7.0, the same clamp), and the
    launch comparison reads its limit as the clamp."""
    import dataclasses

    import torch
    from moe_dispatch.differential import compare_launches

    import aiter.fused_moe_registry as registry
    from aiter import ActivationType
    from aiter.moev2 import hooks
    from aiter.moev2.segments.full_impl import FullImpl
    from aiter.ops.flydsl.fused_moe_gfx942 import _kernel_swiglu_limit
    from aiter.ops.moe_limits import kernel_swiglu_limit

    activation = getattr(ActivationType, activation)
    monkeypatch.setitem(
        registry._IMPLEMENTATIONS,
        "differential_test",
        lambda request, config: request.hidden_states,
    )
    impl = registry.resolve_fused_moe_impl(
        registry.make_fused_moe_impl_kernel_name("differential_test", "unit_config")
    )

    class Call(dict):
        quant_type = gate_mode = None
        dtype = torch.bfloat16

        def __missing__(self, key):
            return None

    call = Call(
        hidden_states=torch.ones(1, 2),
        w1=torch.ones(1, 4, 2),
        w2=torch.ones(1, 2, 2),
        topk_weight=torch.ones(1, 1),
        topk_ids=torch.zeros(1, 1, dtype=torch.int32),
        swiglu_limit=kernel_swiglu_limit(activation, limit),
    )
    call.activation = activation
    run = SimpleNamespace(
        c=call,
        metadata=SimpleNamespace(full_impl=impl, ksplit=0),
        token_num=1,
        block_size_M=None,
        q_dtype_a=None,
        values={},
    )
    with hooks.set_kernel_bench_callable() as v2:
        FullImpl().execute(run, None)
    request = v2[0][1].args[1]
    act = activation.name.lower()
    want = None if activation == ActivationType.Swiglu and limit == 7.0 else limit
    assert _kernel_swiglu_limit(act, request.swiglu_limit) == _kernel_swiglu_limit(
        act, want
    )
    legacy_request = dataclasses.replace(
        request,
        swiglu_limit=limit,
        **{
            f.name: getattr(request, f.name).clone()
            for f in dataclasses.fields(request)
            if isinstance(getattr(request, f.name), torch.Tensor)
        },
    )
    legacy = [("whole_graph", partial(impl, legacy_request))]
    out = torch.empty(1, 2)
    assert not compare_launches(legacy, v2, call, out, out)


def test_a_gfx942_flydsl_plan_record_reads_as_legacys_whole_graph():
    """The differential reads v2's record of a gfx942 FlyDSL pipeline plan as legacy
    records the whole graph it runs as: the backend at the config of the plan's two
    kernels, with the plan's block_m and ksplit; it leaves other records as they
    are."""
    from moe_dispatch.differential import as_legacy_whole_graph

    from aiter.moev2.segments import flydsl_gfx942

    for config, gate_up in (
        ("64_128_128_True:default:0", flydsl_gfx942.gate_up),
        ("16_16_16_False_True:default:0", flydsl_gfx942.decode_gate_up),
    ):
        kernel1, kernel2 = flydsl_gfx942.kernels_of(config)
        record = {
            "block_m": 16,
            "ksplit": 0,
            "stage1": {"fn": record_name(gate_up), "kw": {"kernelName": kernel1}},
            "stage2": {"fn": "x", "kw": {"kernelName": kernel2}},
            "type": "MOEMetadata",
        }
        assert as_legacy_whole_graph(record) == {
            "block_m": 16,
            "ksplit": 0,
            "stage1": None,
            "stage2": None,
            "full_impl": {
                "config": config,
                "implementation": (
                    "ops.flydsl.fused_moe_gfx942.run_flydsl_moe_gfx942_impl"
                ),
                "type": "ResolvedFusedMoeImpl",
            },
            "type": "MOEMetadata",
        }
    other = {"stage1": {"fn": "fused_moe.ck_moe_stage1", "kw": {}}, "stage2": None}
    assert as_legacy_whole_graph(other) is other


def test_the_gpu_differential_compares_a_gfx942_flydsl_plan_by_its_output():
    """Legacy launches the gfx942 FlyDSL pipeline as one whole graph and v2 as its
    stages: the GPU differential leaves their launches to the CPU launch comparison
    (`test_a_gfx942_flydsl_plan_launches_legacys_kernels`) and compares the outputs;
    stages of anything else still differ from legacy's whole graph."""
    import torch
    from moe_dispatch.differential import compare_launches

    from aiter.fused_moe_registry import ResolvedFusedMoeImpl
    from aiter.moev2 import hooks
    from aiter.moev2.segments import flydsl_gfx942
    from aiter.ops.flydsl import fused_moe_gfx942

    impl = ResolvedFusedMoeImpl(
        fused_moe_gfx942.run_flydsl_moe_gfx942_impl, "64_128_128_True:default:0"
    )
    legacy = [("whole_graph", partial(impl, "request"))]
    stage1 = partial(flydsl_gfx942.gate_up, kernelName="k1")
    v2 = [
        ("sort", partial(hooks.run_on_v2, fused_moe_gfx942.prefill_sort, "call")),
        ("stage1", partial(hooks.run_on_v2, stage1, "call", "routing")),
    ]
    call = {"topk_ids": torch.zeros(1, 1, dtype=torch.int32), "expert_mask": None}
    out = torch.empty(1, 2)
    assert compare_launches(legacy, v2, call, out, out) == {}
    other = [("stage1", partial(torch.zeros, 1))]
    assert "stages differ" in compare_launches(legacy, other, call, out, out)[("", "")]


def record_name(fn):
    from moe_dispatch import record

    return record.callable_name(fn)


def test_whole_graph_gpu_case_only_runs_on_its_tuned_architecture():
    from moe_dispatch import gpu_differential

    whole_graph = (1, 4096, 192, 192, 8, "Silu", False, "bf16", False)
    assert whole_graph in gpu_differential.cases("a8w8_pt", gfx="gfx942", cu_num=80)
    assert whole_graph not in gpu_differential.cases(
        "a8w8_pt", gfx="gfx950", cu_num=304
    )


def test_staged_args_compare_scalar_defaults_by_value():
    """`staged_args` refuses a call that sets an argument the staged API does not take,
    unless the argument is at its default: a scalar equal to it counts, though a float
    parsed from text is another object than the default."""
    import inspect

    from moe_dispatch.differential import staged_args

    import aiter.fused_moe as fm

    params = inspect.signature(fm.fused_moe).parameters
    call = {n: None for n, p in params.items() if p.default is p.empty}
    assert staged_args({**call, "post_gemm2_rms_eps": float("0.000001")}) is not None
    assert staged_args({**call, "post_gemm2_rms_eps": 1e-5}) is None


def test_an_unsorted_mxmoe_row_runs_as_legacy_does():
    """The shipped tuned row for this call names an `_unsorted` stage 1, which legacy
    launches without a sort."""
    import torch
    from moe_dispatch import gpu_differential
    from moe_dispatch.differential import captured_logs, moev2_mode

    import aiter.fused_moe as fm
    from aiter.jit.utils.chip_info import get_cu_num

    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    if not _path_supports_device("a4w4"):
        pytest.skip("a4w4 does not support this GPU architecture")
    if get_cu_num() != 256:
        # The tuned lookup does not fall back across CU counts.
        pytest.skip("the shipped _unsorted row is tuned for 256 CUs")
    case = (2, 5120, 640, 384, 6, "Silu", False, "bf16", False, "fp4")
    with moev2_mode("off"), captured_logs() as logs:
        fm.fused_moe(**gpu_differential._make_call("a4w4", case))
    assert any("_unsorted" in msg for _, msg in logs), logs
    assert gpu_differential.run_case("a4w4", case) is None


@pytest.fixture
def gfx950_moe():
    import torch
    from moe_dispatch import gpu_differential

    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

    if (
        not torch.cuda.is_available()
        or get_gfx_runtime() != "gfx950"
        or get_cu_num() != 256
    ):
        pytest.skip("requires gfx950 with 256 CUs")
    return gpu_differential


def test_gptoss_swiglu_bias(gfx950_moe, monkeypatch):
    monkeypatch.setattr(gfx950_moe, "_REFERENCE_WEIGHTS", {})
    # Exercise the reference's SwiGLU clamp as well as both expert biases.
    options = {"bias": True, "reference": True, "scale": 4.0}
    case = (1, 3072, 512, 128, 4, "Swiglu", False, "bf16", False, "fp4", options)
    assert gfx950_moe.run_case("a16w4", case) is None


@pytest.mark.parametrize(
    "case",
    [
        (16, 7168, 256, 256, 8, "Gelu", False, "bf16", False, "fp4", {"q_a": "bf16"}),
        (300, 4096, 512, 64, 4, "Gelu", False, "bf16", True, "fp4", {"q_a": "bf16"}),
        (16, 7168, 256, 256, 8, "Gelu", True, "bf16", False, "fp4", {"q_a": "bf16"}),
    ],
)
def test_a16w4_gelu_runs_ck_as_legacy_does(gfx950_moe, monkeypatch, case):
    """GELU with bf16 activations into MXFP4 weights: CK on the activations quantized
    to MXFP4, as legacy runs it, also with the routing weights in stage 1. The output
    is within MXFP4's quantization error of the torch reference, and closer to it than
    to the SiLU one."""
    from moe_dispatch.differential import moev2_mode

    import aiter.fused_moe as fm
    from aiter import ActivationType, dtypes

    assert gfx950_moe.run_case("a16w4", case) is None
    monkeypatch.setattr(gfx950_moe, "_REFERENCE_WEIGHTS", {})
    call = gfx950_moe._make_call("a16w4", (*case[:10], {**case[10], "reference": True}))
    gfx950_moe._clear_dispatch_caches()
    with moev2_mode("a16w4"):
        out = fm.fused_moe(**call).float()
    want = gfx950_moe._reference(call, None)
    silu = gfx950_moe._reference({**call, "activation": ActivationType.Silu}, None)
    mismatch = gfx950_moe._reference_mismatch(out, want, None, dtypes.fp4x2, None, None)
    assert mismatch is None, mismatch
    assert (out - want).norm() < (out - silu).norm()


def test_a16w4_gelu_takes_num_local_tokens_as_legacy_does(gfx950_moe):
    """GELU's CK plan with a local-token count, which the sort and the MXFP4
    quantization honor, as legacy runs it."""
    options = {"q_a": "bf16", "variant": "num_local_tokens"}
    case = (16, 7168, 256, 256, 8, "Gelu", False, "bf16", False, "fp4", options)
    assert gfx950_moe.run_case("a16w4", case) is None


def test_gptoss_swiglu_bias_on_noncurrent_device(gfx950_moe):
    import torch

    from aiter.fused_moe import fused_moe

    if torch.cuda.device_count() < 2:
        pytest.skip("requires two GPUs")
    case = (1, 3072, 512, 128, 4, "Swiglu", False, "bf16", False, "fp4", {"bias": True})
    call = gfx950_moe._make_call("a16w4", case)
    # One contributing route makes the atomic sum independent of arrival order.
    call["topk_weight"][:, 1:] = 0
    other = (torch.cuda.current_device() + 1) % torch.cuda.device_count()
    with torch.cuda.device(other):
        out = fused_moe(**call).clone()
        assert torch.cuda.current_device() == other
    assert torch.equal(out, fused_moe(**call))


@pytest.mark.parametrize(
    "path, shape, options",
    [
        ("a4w4", (2, 7168, 2048, 32, 8), {}),
        # Above the size the sort zeroes, the row check clears the slots.
        ("a4w4", (64, 7168, 2048, 32, 8), {}),
        ("a8w4", (8, 7168, 384, 384, 6), {"q_a": "fp8", "interleave": True}),
    ],
)
def test_fp4_reduction_ignores_unwritten_slots(
    gfx950_moe, path: str, shape: tuple, options: dict
) -> None:
    import torch

    from aiter.fused_moe import fused_moe

    case = (*shape, "Silu", False, "bf16", False, "fp4", options)
    call = gfx950_moe._make_call(path, case)
    # Fill the slots before sorting coalesces the repeated IDs of a padding row.
    assert torch.count_nonzero(fused_moe(**call)) > 0
    call["topk_ids"].zero_()
    call["topk_weight"].zero_()
    assert torch.count_nonzero(fused_moe(**call)) == 0


def test_deterministic_mxfp4_runs_on_v2_as_legacy_does(gfx950_moe):
    """`deterministic=True` with MXFP4 weights: path a8w4 runs the deterministic cases
    of the GPU differential (64- and 128-row tiles, bias, a SiLU clamp, the generic
    variants, zero-weight and dropped routes) with legacy's launches and log lines, the
    lookup legacy makes after the sort included, and leaves to legacy the calls it
    raises for."""
    cases = [c for c in gfx950_moe._A8W4 if len(c) > 10 and c[10].get("deterministic")]
    assert len(cases) == 20
    problems = []
    for case in cases:
        problem = gfx950_moe.run_case("a8w4", case)
        if problem is None and "legacy" not in case[10]:
            gfx950_moe._clear_dispatch_caches()
            call = gfx950_moe._make_call("a8w4", case)
            outcome = gfx950_moe._v2_outcome("a8w4", call)
            problem = None if outcome == "ran" else f"{case}: v2 {outcome}"
        if problem is not None:
            problems.append(problem)
    assert not problems, "\n".join(problems)


def test_deterministic_mxfp4_on_v2_is_batch_invariant(gfx950_moe):
    """A token's output on v2 is bitwise the same in a batch of 2100 tokens (128-row
    tiles), of 300 and of 1 (64-row tiles), wherever it sits in the batch."""
    import torch
    from moe_dispatch.differential import moev2_mode

    from aiter.fused_moe import fused_moe

    options = {"q_a": "fp8", "interleave": True, "deterministic": True}
    for activation in ("Silu", "Swiglu"):
        case = (
            2100,
            2048,
            512,
            64,
            6,
            activation,
            False,
            "bf16",
            False,
            "fp4",
            options,
        )
        call = gfx950_moe._make_call("a8w4", case)
        gfx950_moe._clear_dispatch_caches()
        assert gfx950_moe._v2_outcome("a8w4", call) == "ran"
        routed = ("hidden_states", "topk_ids", "topk_weight")
        generator = torch.Generator().manual_seed(0)
        with moev2_mode("a8w4"):
            full = fused_moe(**call)
            for rows in (
                torch.arange(300),
                torch.randperm(2100, generator=generator)[:300],
                torch.tensor([1234]),
            ):
                rows = rows.cuda()
                part = fused_moe(**{**call, **{n: call[n][rows] for n in routed}})
                assert torch.equal(part, full[rows]), (activation, rows[:4])


_ZERO_TOKEN_CASES = {
    "two-stage": ("a16w16", (5, 2048, 256, 64, 6, "Silu", False, "bf16", False)),
    "mxfp4": ("a4w4", (5, 2048, 256, 64, 6, "Silu", False, "bf16", False, "fp4")),
    # The shipped row (256 CUs) names an `_unsorted` stage 1, which also sorts.
    "mxfp4 unsorted": (
        "a4w4",
        (2, 5120, 640, 384, 6, "Silu", False, "bf16", False, "fp4"),
    ),
}


@pytest.mark.parametrize("output", [False, True], ids=["new", "callers"])
@pytest.mark.parametrize("kind", list(_ZERO_TOKEN_CASES))
def test_a_zero_token_call_returns_after_the_sort_as_legacy_does(
    monkeypatch, kind, output
):
    """The dummy step of an idle data-parallel rank (#8998): v2 returns an empty
    `(0, model_dim)` output, the caller's where given, as legacy does, without the
    second tuned lookup or a GEMM launch."""
    import importlib

    import torch
    from moe_dispatch import gpu_differential
    from moe_dispatch.differential import moev2_mode

    import aiter.fused_moe as fm
    from aiter.jit.utils.chip_info import get_cu_num
    from aiter.moev2 import hooks
    from aiter.moev2.execute import executor

    path_name, case = _ZERO_TOKEN_CASES[kind]
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    if not _path_supports_device(path_name):
        pytest.skip(f"{path_name} does not support this GPU architecture")
    if kind == "mxfp4 unsorted" and get_cu_num() != 256:
        pytest.skip("the shipped _unsorted row is tuned for 256 CUs")
    call = gpu_differential._make_call(path_name, case)
    for name in ("hidden_states", "topk_ids", "topk_weight"):
        call[name] = call[name][:0]
    model_dim = call["w2"].shape[1]
    if output:
        call["output"] = torch.empty(
            (0, model_dim), dtype=call["hidden_states"].dtype, device="cuda"
        )
    local = importlib.import_module(f"aiter.moev2.migration.{path_name}").LOCAL
    runs, relookups, launches = [], [], []
    run, relookup = executor.run, local.relookup

    def counted_run(c, metadata, plan, *args, **kwargs):
        runs.append((metadata, plan))
        return run(c, metadata, plan, *args, **kwargs)

    gpu_differential._clear_dispatch_caches()
    monkeypatch.setattr(executor, "run", counted_run)
    monkeypatch.setattr(
        local, "relookup", lambda *a: relookups.append(a) or relookup(*a)
    )
    with moev2_mode("off"):
        expected = fm.fused_moe(**call)
    with moev2_mode(path_name), hooks.legacy_kernel_bench(launches):
        out = fm.fused_moe(**call)

    [(metadata, plan)] = runs
    assert not metadata.run_1stage
    if kind == "mxfp4 unsorted":
        assert plan.segments[0].segment.name == "mxmoe.gemm1_unsorted"
    assert out.shape == expected.shape == (0, model_dim)
    assert out.dtype == expected.dtype
    if output:
        assert out is call["output"] and expected is call["output"]
    assert relookups == []
    assert launches == []


@pytest.mark.parametrize("env_read", ["once", "call"])
@pytest.mark.parametrize(
    "path_name, case, kernel_name",
    [
        (
            "a4w4",
            (5, 2048, 256, 64, 6, "Silu", False, "bf16", False, "fp4"),
            "flydsl_moe2_afp4_wfp4_bf16_t32x128x256_atomic_bnt2",
        ),
        (
            "fhmoe",
            (64, 256, 128, 9, 2, "Silu", False, "bf16", False, "fp4"),
            "flydsl_moe2_afp8_wfp4_bf16_t32x128x128_atomic_bnt2",
        ),
    ],
    ids=["a4w4", "fhmoe"],
)
def test_stage2_reduces_as_the_sort_prepared_its_output(
    monkeypatch, env_read, path_name, case, kernel_name
):
    """AITER_FLYDSL_FORCE_REDUCE from 1 to 0 between two calls of one process, on a
    FlyDSL kernel whose GEMM2 is atomic: a shipped a4w4 row, and the FHMoE heuristic's
    kernel (its stage 2 runs through the FHMoE wrappers). With AITER_MOEV2_ENV_READ=once
    the second call keeps the first call's plan: its sort leaves the output unzeroed
    for a route reduction, so stage 2 must take the plan's reading and reduce. With
    `call` the second call zeroes the output and accumulates. The caller's output
    starts as NaN, so an accumulation into an output the sort did not zero shows."""
    import torch
    from moe_dispatch import gpu_differential
    from moe_dispatch.differential import moev2_mode

    import aiter.fused_moe as fm
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
    from aiter.moev2 import hooks

    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    if get_gfx_runtime() != "gfx950":
        pytest.skip("the FlyDSL kernels are gfx950's")
    if path_name == "a4w4" and get_cu_num() != 256:
        # The tuned lookup does not fall back across CU counts.
        pytest.skip("the shipped atomic FlyDSL row is tuned for gfx950 with 256 CUs")
    call = gpu_differential._make_call(path_name, case)
    monkeypatch.setenv("AITER_MOEV2_ENV_READ", env_read)
    gpu_differential._clear_dispatch_caches()
    expected = {}
    for force_reduce in ("1", "0"):
        monkeypatch.setenv("AITER_FLYDSL_FORCE_REDUCE", force_reduce)
        with moev2_mode("off"):
            expected[force_reduce == "1"] = fm.fused_moe(**call).clone()

    launches, outputs = [], []
    # One mode switch: switching reloads the environment v2 read once.
    with moev2_mode(path_name):
        for force_reduce in ("1", "0"):
            monkeypatch.setenv("AITER_FLYDSL_FORCE_REDUCE", force_reduce)
            nan = torch.full_like(expected[True], float("nan"))
            with hooks.legacy_kernel_bench(launches):
                outputs.append(fm.fused_moe(**call, output=nan).clone())

    stage2 = [launch for name, launch in launches if name == "stage2"]
    assert [s.keywords["kernelName"] for s in stage2] == [kernel_name] * 2
    reduced = [s.keywords["force_reduce"] for s in stage2]
    assert reduced == [True, env_read == "once"]
    for out, reduce in zip(outputs, reduced):
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out, expected[reduce], atol=1e-2, rtol=1.6e-2)


def test_an_asm_1x128_stage1_row_runs_as_legacy_does(monkeypatch, tmp_path):
    """The GPU test of the hibernating `asm.stage1_1x128`: the shipped rows that named
    it name FlyDSL now, so the call gets the row they replaced, for the running GPU."""
    import pandas as pd
    import torch
    from moe_dispatch import gpu_differential
    from moe_dispatch.differential import captured_logs, moev2_mode

    import aiter.fused_moe as fm
    from aiter import dtypes
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
    from aiter.moev2.dispatch import tuned

    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    if not _path_supports_device("a8w8_blockscale"):
        pytest.skip("a8w8_blockscale does not support this GPU architecture")
    if get_gfx_runtime() != "gfx942":
        # Elsewhere its fp8 rows and scales differ from run to run (todo 5.128).
        pytest.skip("legacy's ASM 1x128 stage 1 repeats itself on gfx942 only")
    case = (16, 7168, 2048, 33, 10, "Silu", False, "bf16", False)
    stem = (
        "256x16x128x256_1x4_MulABScaleExpertWeightA8W8blkscale_v1_Nswizzle0_Quant4_"
        "MulRoutedWeight"
    )
    row = {
        "gfx": get_gfx_runtime(),
        "cu_num": get_cu_num(),
        "token": 16,
        "model_dim": 7168,
        "inter_dim": 2048,
        "expert": 33,
        "topk": 10,
        "act_type": "ActivationType.Silu",
        "dtype": "torch.bfloat16",
        "q_dtype_a": str(dtypes.fp8),
        "q_dtype_w": str(dtypes.fp8),
        "q_type": "QuantType.per_1x128",
        "use_g1u1": 1,
        "doweight_stage1": 0,
        "block_m": 16,
        "ksplit": 0,
        "run_1stage": 0,
        "kernelName1": (
            "_ZN5aiter59fmoe_stage1_bf16_pertokenFp8_blockscale_g1u1_16x256_2tg_pf3E"
        ),
        "kernelName2": f"moe_ck2stages_gemm2_{stem}1_F8_F8_B16",
    }
    table = tmp_path / "tuned_fmoe.csv"
    pd.DataFrame([row]).to_csv(table, index=False)
    columns = tuned.index_columns(False)
    monkeypatch.setattr(fm, "cfg_2stages", tuned.read_table(str(table), columns, False))
    monkeypatch.setenv("AITER_MOEV2_TUNED_TABLE", str(table))
    monkeypatch.setenv("AITER_MOEV2_TUNED_TABLE_MODE", "replace")
    fm.get_2stage_cfgs.cache_clear()
    tuned.clear_cache()
    with moev2_mode("off"), captured_logs() as logs:
        fm.fused_moe(**gpu_differential._make_call("a8w8_blockscale", case))
    assert any("pertokenFp8_blockscale" in msg for _, msg in logs), logs
    assert gpu_differential.run_case("a8w8_blockscale", case) is None


def _kernel(*args, **kwargs):
    pass


def _stage2(a2, sorted_ids, block_m=32):
    return [("stage2", partial(_kernel, a2, sorted_ids, block_m=block_m))]


def _compare(legacy, v2, legacy2=None):
    import torch
    from moe_dispatch.differential import compare_launches

    call = {"topk_ids": torch.zeros(4, 2, dtype=torch.int32), "expert_mask": None}
    out = torch.empty(1)
    return compare_launches(legacy, v2, call, out, out, legacy2)


@pytest.mark.parametrize("dtype", ["bfloat16", "float8_e4m3fn"])
def test_launch_floats_may_differ_by_rounding_only(dtype):
    import torch

    dtype = getattr(torch, dtype)
    ids = torch.arange(8, dtype=torch.int32)
    a2 = torch.linspace(0.5, 4, 8).to(dtype)
    # The next representable values up (positive, so the raw bits plus one).
    bits = torch.uint8 if a2.element_size() == 1 else torch.int16
    one_ulp = (a2.view(bits) + 1).view(dtype)
    assert not _compare(_stage2(a2, ids), _stage2(one_ulp, ids))
    far = (a2.float() * 1.5).to(dtype)
    problems = _compare(_stage2(a2, ids), _stage2(far, ids))
    assert list(problems) == [("stage2", 0)], problems
    # Legacy's own second run spreads as far: rounding of a non-repeatable kernel.
    assert not _compare(_stage2(a2, ids), _stage2(far, ids), _stage2(far, ids))


def test_launch_integers_and_arguments_stay_exact():
    import torch

    a2 = torch.ones(8, dtype=torch.bfloat16)
    ids = torch.arange(8, dtype=torch.int32)
    shifted = ids.clone()
    shifted[3] += 1
    spread = _stage2(a2, shifted)
    assert list(_compare(_stage2(a2, ids), _stage2(a2, shifted), spread)) == [
        ("stage2", 1)
    ]
    assert list(_compare(_stage2(a2, ids), _stage2(a2, ids, block_m=64))) == [
        ("stage2", "block_m")
    ]


def test_launch_non_finite_values_must_match():
    import torch

    ids = torch.arange(4, dtype=torch.int32)
    a2 = torch.tensor([1.0, 2.0, float("inf"), 4.0], dtype=torch.bfloat16)
    nan = a2.clone()
    nan[2] = float("nan")
    assert list(_compare(_stage2(a2, ids), _stage2(nan, ids))) == [("stage2", 0)]


def test_launch_equal_nans_pass_and_legacy_noise_excuses_no_new_ones():
    import torch

    ids = torch.arange(4, dtype=torch.int32)
    legacy = torch.tensor([1.0, 2.0, float("nan"), 4.0], dtype=torch.bfloat16)
    # Same NaN, and a rounding flip elsewhere so the tensors are not bitwise equal.
    flipped = legacy.clone()
    flipped[0] = (legacy[:1].view(torch.int16) + 1).view(torch.bfloat16)
    assert not _compare(_stage2(legacy, ids), _stage2(flipped, ids))
    # Legacy's second run has inf where the first has 3: v2 may match either run there,
    # but a NaN in another slot is still a difference.
    first = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16)
    second = torch.tensor([1.0, 2.0, float("inf"), 4.0], dtype=torch.bfloat16)
    assert not _compare(_stage2(first, ids), _stage2(second, ids), _stage2(second, ids))
    new_nan = second.clone()
    new_nan[0] = float("nan")
    assert list(
        _compare(_stage2(first, ids), _stage2(new_nan, ids), _stage2(second, ids))
    ) == [("stage2", 0)]


_SLOTS = [(k << 24) | t for t in range(4) for k in range(2)]


def _sorted_launches(
    inter,
    a1_scale,
    slots=_SLOTS,
    func=_kernel,
    a1=None,
    out=None,
    num_valid=(12,),
    **stage1_kw,
):
    """A 2-stage recording over 4 tokens x topk 2 in blocks of 4: 8 routed rows of
    expert 0 (in the order of `slots`), then a block of padding (token id 4)."""
    import torch

    sorted_ids = torch.tensor(list(slots) + [4] * 4, dtype=torch.int32)
    stage1 = partial(
        func,
        torch.ones(4, 64, dtype=torch.bfloat16) if a1 is None else a1,
        None,
        None,
        sorted_ids,
        torch.zeros(3, dtype=torch.int32),
        torch.tensor(num_valid, dtype=torch.int32),
        out,
        2,
        block_m=4,
        a1_scale=a1_scale,
        **stage1_kw,
    )
    return [("stage1", stage1), ("stage2", partial(_kernel, inter, block_m=4))]


def _compare_sorted(legacy, v2, legacy2=None, **inputs):
    import torch
    from moe_dispatch.differential import compare_launches

    call = {
        "topk_ids": torch.zeros(4, 2, dtype=torch.int32),
        "expert_mask": None,
        "hidden_states": torch.empty(4, 64),
        "w1": torch.empty(2, 64, 64),
        "w2": torch.empty(2, 64, 32),
        **inputs,
    }
    out = torch.empty(1)
    return compare_launches(legacy, v2, call, out, out, legacy2)


def test_sorted_rows_compare_in_any_order_inside_an_expert():
    import torch

    from aiter import dtypes

    scale = torch.zeros(32, 8, dtype=torch.uint8).view(dtypes.fp8_e8m0)
    raw = torch.randint(0, 256, (12, 16), dtype=torch.uint8)
    inter = raw.view(dtypes.fp4x2)
    # v2's sort put rows 0 and 5 of the expert the other way round, and stage 1 wrote
    # its sorted rows in that order: the same rows, so no difference.
    order = [5, 1, 2, 3, 4, 0, 6, 7]
    swapped = [_SLOTS[i] for i in order]
    moved = raw.clone()
    moved[:8] = raw[order]
    moved = moved.view(dtypes.fp4x2)
    legacy = _sorted_launches(inter, scale)
    assert not _compare_sorted(legacy, _sorted_launches(moved, scale, swapped))
    # The same sort, but the rows written in legacy's order: row 0 and 5 differ.
    problems = _compare_sorted(legacy, _sorted_launches(inter, scale, swapped))
    assert list(problems) == [("stage2", 0)], problems


def test_caller_weight_scales_compare_whole_whatever_the_sort_order():
    import torch

    from aiter import dtypes

    scale = torch.zeros(32, 8, dtype=torch.uint8).view(dtypes.fp8_e8m0)
    inter = torch.zeros(12, 16, dtype=torch.bfloat16)
    # As many rows as a sorted MX scale, but the caller's: not read in sorted order.
    w1_scale = torch.randint(0, 256, (32, 8), dtype=torch.uint8).view(dtypes.fp8_e8m0)
    swapped = [_SLOTS[i] for i in [5, 1, 2, 3, 4, 0, 6, 7]]
    legacy = _sorted_launches(inter, scale, w1_scale=w1_scale)
    v2 = _sorted_launches(inter, scale, swapped, w1_scale=w1_scale)
    assert not _compare_sorted(legacy, v2, w1_scale=w1_scale)


def test_sort_layout_differences_are_still_reported():
    import torch

    from aiter import dtypes

    scale = torch.zeros(32, 8, dtype=torch.uint8).view(dtypes.fp8_e8m0)
    inter = torch.zeros(12, 16, dtype=torch.bfloat16)
    # A routed row at a padding position: the layout differs, whatever the order.
    shifted = list(_SLOTS[:7]) + [4]
    legacy = _sorted_launches(inter, scale)
    v2 = _sorted_launches(inter, scale, shifted)
    v2[0][1].args[3][8] = _SLOTS[7]
    assert list(_compare_sorted(legacy, v2)) == [("stage1", "sort")]


def _int8_runs(stage1_func):
    """`run(n)`: a recording whose stage 2 reads an int8 tensor of zeros but one value
    `n`, after a stage 1 launched as `stage1_func`."""
    import torch

    from aiter import QuantType

    def run(n):
        a2 = torch.zeros(4, 2, 8, dtype=torch.int8)
        a2[1, 0, 3] = n
        stage1 = _sorted_launches(
            None, None, func=stage1_func, quant_type=QuantType.per_Token
        )[0]
        return [stage1, ("stage2", partial(_kernel, a2, block_m=4))]

    return run


def test_integers_after_an_unrepeatable_stage1_follow_legacy_spread():
    from aiter.moev2.segments.asm import asm_stage1

    run = _int8_runs(asm_stage1)
    # Legacy's two runs 3 apart: v2 may be up to 6 off.
    assert not _compare_sorted(run(0), run(6), run(3))
    assert list(_compare_sorted(run(0), run(7), run(3))) == [("stage2", 0)]
    # Legacy repeats itself on this case: one step.
    assert not _compare_sorted(run(0), run(1), run(0))
    assert list(_compare_sorted(run(0), run(2), run(0))) == [("stage2", 0)]


def test_integers_after_other_stage1_kernels_stay_bitwise_equal():
    run = _int8_runs(_kernel)
    assert list(_compare_sorted(run(0), run(1), run(1))) == [("stage2", 0)]


def test_unrepeatable_stage1_inputs_and_num_valid_ids_stay_bitwise_equal():
    import torch

    from aiter import QuantType
    from aiter.moev2.segments.asm import asm_stage1

    def run(a1_value, num_valid=(12, 4)):
        a1 = torch.zeros(4, 64, dtype=torch.int8)
        a1[0, 0] = a1_value
        return _sorted_launches(
            None,
            None,
            func=asm_stage1,
            a1=a1,
            num_valid=num_valid,
            quant_type=QuantType.per_Token,
        )[:1]

    # The int8 activations stage 1 reads are its input, not its output.
    assert list(_compare_sorted(run(0), run(1), run(0))) == [("stage1", 0)]
    # num_valid_ids is compared whole (the sort layout reads only its first value).
    problems = _compare_sorted(run(0), run(0, (12, 5)), run(0))
    assert list(problems) == [("stage1", 5)], problems


def test_only_failures_of_unrepeatable_legacy_cases_may_be_rerun():
    from moe_dispatch.differential import _LEGACY_NOISE, may_be_legacy_noise

    assert may_be_legacy_noise(f"a8w8_pt: values differ {_LEGACY_NOISE}ASM stage 1]")
    assert may_be_legacy_noise("a16wi4: legacy output not repeatable: ...")
    assert not may_be_legacy_noise("a4w4: launches differ: stage1[3]: values differ")


def test_asm_1x128_stage1_buffer_compares_rows_and_scales_in_their_own_dtypes():
    import torch

    from aiter import QuantType, dtypes
    from aiter.moev2.segments.asm import asm_stage1

    # 4 tokens x topk 2 x inter 128 fp8 rows, then 1 row holding 4 x 2 x 128 / 128 fp32
    # scales (32 bytes) and 224 bytes nobody writes.
    a1 = torch.zeros(4, 64, dtype=torch.uint8).view(dtypes.fp8)
    a1_scale = torch.ones(4, 1, dtype=torch.float32)
    rows = torch.randint(0, 100, (4, 2, 128), dtype=torch.uint8)
    scales = torch.linspace(0.5, 2.0, 8, dtype=torch.float32)

    def buffer(tail, scale_values=scales):
        extra = torch.cat([scale_values.view(torch.uint8), tail]).view(1, 2, 128)
        return torch.cat([rows, extra]).view(dtypes.fp8)

    def run(out):
        return _sorted_launches(
            torch.zeros(1),
            a1_scale,
            func=asm_stage1,
            a1=a1,
            out=out,
            quant_type=QuantType.per_1x128,
        )

    tail = torch.randint(0, 256, (224,), dtype=torch.uint8)
    garbage = tail.clone()
    garbage[:16] = 0x7F  # NaN as fp8, in bytes nobody writes
    assert not _compare_sorted(run(buffer(tail)), run(buffer(garbage)))
    far = scales.clone()
    far[3] *= 1.5
    problems = _compare_sorted(run(buffer(tail)), run(buffer(tail, far)))
    assert list(problems) == [("stage1", "6.scales")], problems


def test_sorted_fp4_rows_compare_bitwise_at_the_routed_rows_only():
    import torch

    from aiter import dtypes

    def fp4(raw):
        return raw.view(dtypes.fp4x2)

    scale = torch.zeros(32, 8, dtype=torch.uint8).view(dtypes.fp8_e8m0)
    inter = torch.randint(0, 256, (12, 16), dtype=torch.uint8)
    padding = inter.clone()
    padding[10] ^= 1
    assert not _compare_sorted(
        _sorted_launches(fp4(inter), scale), _sorted_launches(fp4(padding), scale)
    )
    routed = inter.clone()
    routed[3, 0] ^= 1
    problems = _compare_sorted(
        _sorted_launches(fp4(inter), scale), _sorted_launches(fp4(routed), scale)
    )
    assert (
        list(problems) == [("stage2", 0)] and "values differ" in problems["stage2", 0]
    )


def test_sorted_mx_scales_compare_only_the_bytes_the_quant_kernels_write():
    import torch
    from moe_dispatch.differential import _sorted_scale_defined

    from aiter import dtypes

    inter = torch.zeros(12, 16, dtype=torch.bfloat16)
    raw = torch.randint(0, 256, (32, 8), dtype=torch.uint8)
    # model_dim 64: 2 groups of 32, padded to 8 columns; the 8 routed rows.
    defined = set(_sorted_scale_defined(torch.arange(8), 2, 8).tolist())
    unwritten = next(i for i in range(raw.numel()) if i not in defined)
    written = min(defined)

    def flipped(index):
        bits = raw.clone().view(-1)
        bits[index] ^= 1
        return bits.view(32, 8).view(dtypes.fp8_e8m0)

    legacy = _sorted_launches(inter, raw.view(dtypes.fp8_e8m0))
    assert not _compare_sorted(legacy, _sorted_launches(inter, flipped(unwritten)))
    problems = _compare_sorted(legacy, _sorted_launches(inter, flipped(written)))
    assert list(problems) == [("stage1", "a1_scale")], problems


def test_native_a4w4_scale_layout_has_16_row_chunks_and_duplicated_bytes():
    import torch
    from moe_dispatch.differential import _sorted_scale_defined

    # Sorted row 17, scale column 5, 16 padded columns: chunk 1 (128 dwords each),
    # lane 1, column group (ku 0, wave group 1) at dword 1 * 128 + 1 * 16 + 1, its
    # 16-bit half 1 (bytes 2 and 3). The generic layout: chunk 0, row half 1, byte 71.
    native = _sorted_scale_defined(torch.tensor([17]), 6, 16, native=True)
    assert native[10:12].tolist() == [145 * 4 + 2, 145 * 4 + 3]
    assert _sorted_scale_defined(torch.tensor([17]), 6, 16)[5].item() == 71


def test_native_a4w4_stage2_scale_compares_both_bytes_in_sorted_order():
    import torch

    inter = torch.zeros(12, 16, dtype=torch.bfloat16)
    raw = torch.randint(0, 256, (32, 8), dtype=torch.uint8)

    def run(a2_scale, slots=_SLOTS):
        stage1, (_, stage2) = _sorted_launches(
            inter, None, slots, native_scale_layout=True
        )
        return [stage1, ("stage2", partial(stage2, a2_scale=a2_scale))]

    # Inter dim 32: one scale column, the bytes 4 * row and 4 * row + 1 of chunk 0.
    swapped = [_SLOTS[i] for i in [5, 1, 2, 3, 4, 0, 6, 7]]
    moved = raw.clone().view(-1)
    moved[[0, 1, 20, 21]] = moved[[20, 21, 0, 1]]
    assert not _compare_sorted(run(raw), run(moved.view(32, 8), swapped))
    second_byte = raw.clone().view(-1)
    second_byte[1] ^= 1
    problems = _compare_sorted(run(raw), run(second_byte.view(32, 8)))
    assert list(problems) == [("stage2", "a2_scale")], problems


def test_every_gpu_case_variant_is_defined():
    from moe_dispatch import gpu_differential

    variants = {
        gpu_differential.case_variant(case)
        for path in gpu_differential._CASES
        for case in gpu_differential.cases(path, gfx="gfx942", cu_num=80)
    } - {None}
    assert variants <= set(gpu_differential._VARIANTS)
    for path in gpu_differential._CASES:
        for case in gpu_differential.cases(path, gfx="gfx942", cu_num=80):
            # Field 10 is the weight format, field 11 the call options.
            assert len(case) in (9, 10, 11), case
            assert len(case) < 10 or case[9] not in gpu_differential._VARIANTS, case
            assert len(case) < 11 or isinstance(case[10], dict), case
    for path, variant in gpu_differential._RAISES:
        assert any(
            gpu_differential.case_variant(case) == variant
            for case in gpu_differential.cases(path, gfx="gfx942", cu_num=80)
        ), (path, variant)


@pytest.mark.parametrize(
    "module, known",
    [
        ("module_moe_ck2stages_abi2_f8_f8_preshuffle_on_b16_silu_per_1x32_mulWeightStage2", True),
        ("module_moe_ck2stages_abi2_f8_fp4x2_preshuffle_on_b16_situv2_per_1x32_mulWeightStage2", True),
        ("module_moe_ck2stages_f8_f8_preshuffle_on_b16_swiglu_per_1x128_mulWeightStage2", True),
        ("module_moe_ck2stages_f8_f8_preshuffle_on_b16_silu_per_1x128_mulWeightStage2", False),
        ("module_moe_ck2stages_abi2_bf16_bf16_preshuffle_off_b16_silu_no_mulWeightStage2", False),
        ("module_moe_asm", False),
    ],
)  # fmt: skip
def test_only_legacy_modules_that_never_build_may_fail_to_build(module, known):
    from moe_dispatch import gpu_differential

    assert bool(gpu_differential._KNOWN_BUILD_FAILS.match(module)) is known


def test_perf_baseline_rejects_partial_token_results(monkeypatch):
    from moe_dispatch import perf_baseline

    result = SimpleNamespace(stdout='@@RESULT@@[{"token": 1, "us": 2.5}]\n', stderr="")
    monkeypatch.setattr(perf_baseline.subprocess, "run", lambda *a, **k: result)
    with pytest.raises(RuntimeError, match=r"missing=\['16'\]"):
        perf_baseline.run_case(perf_baseline.CASES[0], (1, 16))


@pytest.fixture
def perf_check(monkeypatch, tmp_path, capsys):
    """Run `perf_baseline.main` on a fake gfx942 with baselines under tmp_path; the
    measurement returns `measured` and records which cases it was asked for."""
    from moe_dispatch import perf_baseline

    measured, asked = {}, []

    def measure(gfx, names=None):
        asked.append(names)
        return dict(measured)

    monkeypatch.setattr(perf_baseline, "_gfx", lambda: "gfx942")
    monkeypatch.setattr(perf_baseline, "GOLDEN_DIR", tmp_path)
    monkeypatch.setattr(perf_baseline, "measure", measure)

    def check(*argv, baseline=None):
        if baseline is not None:
            (tmp_path / "perf_gfx942.json").write_text(
                json.dumps({"gfx": "gfx942", "us": baseline})
            )
        code = perf_baseline.main(["--check", *argv])
        return code, capsys.readouterr().out

    return SimpleNamespace(check=check, measured=measured, asked=asked)


def test_perf_check_rejects_requested_cases_without_a_baseline(perf_check):
    code, out = perf_check.check(
        "--case", "qwen3_235b_tp8_bf16", baseline={"dsv3_tp8_pt": {"1": 10.0}}
    )
    assert code == 1 and perf_check.asked == []
    assert "['qwen3_235b_tp8_bf16']" in out
    assert "--record --case qwen3_235b_tp8_bf16" in out


def test_perf_baseline_refuses_an_arch_without_cases(
    perf_check, monkeypatch, tmp_path, capsys
):
    from moe_dispatch import perf_baseline

    assert not any("gfx1250" in case[-1] for case in perf_baseline.CASES)
    monkeypatch.setattr(perf_baseline, "_gfx", lambda: "gfx1250")
    for mode in ("--record", "--check"):
        assert perf_baseline.main([mode]) == 1
        assert "no perf case runs on gfx1250" in capsys.readouterr().out
    assert perf_check.asked == [] and not list(tmp_path.iterdir())

    monkeypatch.setattr(perf_baseline, "_gfx", lambda: "gfx942")
    assert perf_baseline.main(["--record", "--case", "dsv3_tp8_a4w4"]) == 1
    assert "do not run on gfx942" in capsys.readouterr().out
    assert perf_check.asked == [] and not list(tmp_path.iterdir())


def test_perf_check_rejects_a_missing_file_and_other_arch_cases(perf_check):
    code, out = perf_check.check("--case", "dsv3_tp8_pt")
    assert code == 1 and "record one first" in out
    code, out = perf_check.check("--case", "dsv3_tp8_a4w4", baseline={})
    assert code == 1 and "do not run on gfx942" in out
    assert perf_check.asked == []


def test_perf_check_without_cases_needs_every_case_of_the_arch(perf_check):
    from moe_dispatch import perf_baseline

    gfx942 = [c[0] for c in perf_baseline.CASES if "gfx942" in c[-1]]
    code, out = perf_check.check(baseline={gfx942[0]: {"1": 10.0}})
    assert code == 1 and perf_check.asked == []
    assert str(gfx942[1:]) in out


def test_perf_check_compares_the_requested_cases(perf_check):
    baseline = {"dsv3_tp8_pt": {"1": 10.0}, "qwen3_235b_tp8_bf16": {"1": 10.0}}
    perf_check.measured["qwen3_235b_tp8_bf16"] = {"1": 10.5}
    code, _ = perf_check.check("--case", "qwen3_235b_tp8_bf16", baseline=baseline)
    assert code == 0 and perf_check.asked == [["qwen3_235b_tp8_bf16"]]
    perf_check.measured["qwen3_235b_tp8_bf16"] = {"error": "boom"}
    code, out = perf_check.check("--case", "qwen3_235b_tp8_bf16")
    assert code == 1 and "MISSING qwen3_235b_tp8_bf16 M=1" in out


def test_dispatch_plans_match_legacy():
    proc = subprocess.run(
        [sys.executable, str(_HERE / "moe_dispatch" / "differential.py"), "--check"],
        cwd=_HERE.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        proc.stdout[-6000:]
        + proc.stderr[-3000:]
        + "\nv2 must make the same choice as legacy for every key it claims."
    )


# Prints `{"gfx950": compare("gfx950", shard=...)}` for some gfx950 keys, each fifth
# repeated as a row repeated in the tuned table is, with one known_declines.py entry
# left out so that problems arise. Arguments: the tests directory, the repository
# root, "serial" or the shard "I/N", and the name of the entry left out.
_SOME_KEYS = """
import json, sys

sys.path[:0] = sys.argv[1:3]
from moe_dispatch import snapshot

snapshot._setup()
from moe_dispatch import differential, known_declines

every_key, find = snapshot.dispatch_keys, known_declines.find


def some_keys(gfx, cu_num):
    keys = every_key(gfx, cu_num)[::250]
    return keys + keys[::5]


def find_but_one(path_name, problem, reason):
    entry = find(path_name, problem, reason)
    return None if entry is not None and entry.name == sys.argv[4] else entry


snapshot.dispatch_keys, known_declines.find = some_keys, find_but_one
shard = None if sys.argv[3] == "serial" else tuple(map(int, sys.argv[3].split("/")))
print(json.dumps({"gfx950": differential.compare("gfx950", shard=shard)}))
"""


# Prints `compare("gfx950")` for some gfx950 keys with an intended difference, every
# path's dispatch raising where it would claim the key. Arguments: the tests directory
# and the repository root.
_RAISING_DISPATCH = """
import dataclasses, json, sys

sys.path[:0] = sys.argv[1:3]
from moe_dispatch import snapshot

snapshot._setup()
from aiter.moev2 import api, paths
from moe_dispatch import differential, intended_differences

every_key, every_path = snapshot.dispatch_keys, paths.registered


def intended_keys(gfx, cu_num):
    keys = []
    for key in every_key(gfx, cu_num):
        kwargs = key.call_kwargs()
        if kwargs.get("swiglu_limit") is None:
            continue
        try:
            problem = api.problem_from_key(key.args, kwargs)
        except Exception:
            continue
        if intended_differences.find(problem, kwargs.get("swiglu_limit")):
            keys.append(key)
    return keys[::max(1, len(keys) // 8)]


def raising(dispatch_record):
    def dispatch(args, kwargs):
        plan = dispatch_record(args, kwargs)
        if plan is not None:
            raise RuntimeError("broken dispatcher")
        return plan

    return dispatch


def raising_paths():
    return {
        name: dataclasses.replace(p, dispatch_record=raising(p.dispatch_record))
        if p.dispatch_record is not None and p.entry != "fhmoe"
        else p
        for name, p in every_path().items()
    }


snapshot.dispatch_keys, paths.registered = intended_keys, raising_paths
print(json.dumps(differential.compare("gfx950")))
"""


def test_a_reference_case_rejects_an_output_its_quantization_does_not_explain():
    """A clamped output must be within its activations' quantization error of the torch
    reference, besides much closer to it than to the other clamp's: a zero output is
    1.0 away, however far apart the clamps are."""
    import torch
    from moe_dispatch.gpu_differential import _reference_mismatch

    from aiter import dtypes

    torch.manual_seed(0)
    want = torch.randn(64, 256)
    away = want * 9
    noise = torch.randn(64, 256)
    noise *= want.norm() / noise.norm()

    def mismatch(out, q_dtype_a):
        return _reference_mismatch(out, want, away, q_dtype_a, 0.5, None)

    for q_dtype_a in (dtypes.bf16, dtypes.fp8, dtypes.fp4x2):
        assert "above" in mismatch(torch.zeros_like(want), q_dtype_a), q_dtype_a
        assert mismatch(want + 0.01 * noise, q_dtype_a) is None, q_dtype_a
    assert mismatch(want + 0.3 * noise, dtypes.fp4x2) is None
    assert "above 0.02 for" in mismatch(want + 0.3 * noise, dtypes.bf16)
    assert "from the one at clamp" in _reference_mismatch(
        want + 0.3 * noise, want, want * 2, dtypes.fp4x2, 0.5, None
    )


def test_only_legacys_reroute_waives_a_swiglu_limit_of_7():
    """v2 dispatches a Swiglu limit of 7.0 as None: a difference from legacy is
    intended only where legacy reads the value, its bf16 a16wmix reroute."""
    from moe_dispatch import arch_sim, intended_differences

    from aiter import ActivationType, QuantType, dtypes
    from aiter.moev2.problem import MoeProblem

    def find(q_dtype, quant_type, gfx, cu_num):
        args = (64, 2048, 256, 8, 2, dtypes.bf16, q_dtype, q_dtype, quant_type, True)
        args += (ActivationType.Swiglu, False, 0, 0)
        p = MoeProblem.from_legacy_key(
            *args, is_shuffled=True, swiglu_limit=7.0, arch=gfx, cu_num=cu_num
        )
        entry = intended_differences.find(p, 7.0)
        return entry and entry.name

    with arch_sim.simulated_arch("gfx950") as (gfx, cu_num):
        assert find(dtypes.bf16, QuantType.No, gfx, cu_num) == (
            "a Swiglu limit legacy reroutes bf16 for (5.157)"
        )
        assert find(dtypes.fp8, QuantType.per_Token, gfx, cu_num) is None


def test_a_v2_exception_is_no_intended_difference():
    """An intended difference waives a claimed key's plan and log changes, not a v2
    exception where legacy builds a plan."""
    proc = subprocess.run(
        [sys.executable, "-c", _RAISING_DISPATCH, str(_HERE), str(_HERE.parent)],
        cwd=_HERE.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    outcomes, problems, _, intended = json.loads(proc.stdout.splitlines()[-1])
    claimed = [label for label in outcomes["claimed"] if not label.endswith("|fhmoe")]
    assert claimed
    raised = [p for p in problems if "RuntimeError: broken dispatcher" in p]
    assert len(raised) == len(claimed), problems
    assert not intended


def test_the_shards_together_check_what_the_serial_run_checks():
    """`differential.py --check --jobs N` merges the results of N worker processes,
    each checking one shard of the keys: the merged results must equal the serial
    run's, outcome, problem, known-decline and intended-difference count alike."""
    from moe_dispatch import differential

    left_out = "g1u0 on the CK or ASM 2-stage branch (5.3)"
    runs = {
        run: subprocess.Popen(
            [sys.executable, "-c", _SOME_KEYS, str(_HERE), str(_HERE.parent)]
            + [run, left_out],
            cwd=_HERE.parent,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for run in ("serial", "0/3", "1/3", "2/3")
    }
    results = {}
    for run, proc in runs.items():
        stdout, stderr = proc.communicate()
        assert proc.returncode == 0, stderr[-3000:]
        results[run] = json.loads(stdout.splitlines()[-1])
    serial = results.pop("serial")["gfx950"]
    shards = list(results.values())
    outcomes, problems, known, intended = differential._merge(shards)["gfx950"]
    assert outcomes == serial[0]
    assert sorted(problems) == sorted(serial[1])
    assert known == serial[2]
    assert intended == serial[3]
    labels = [
        {label for by_label in shard["gfx950"][0].values() for label in by_label}
        for shard in shards
    ]
    assert sum(map(len, labels)) == len(set().union(*labels))
    # The keys cover claims, the |fhmoe variants, known and unlisted declines.
    assert serial[0]["claimed"] and serial[2]
    assert any(label.endswith("|fhmoe") for label in serial[0]["claimed"])
    assert any("known_declines.py does not list it" in p for p in serial[1])


def _shard(claimed, problems=(), known=None, intended=None):
    from moe_dispatch.differential import OUTCOMES

    outcomes = {name: {} for name in OUTCOMES}
    outcomes["claimed"] = claimed
    return {"gfx942": [outcomes, list(problems), known or {}, intended or {}]}


@pytest.fixture
def workers(monkeypatch):
    """`differential.main` with fake `--jobs` workers: the test appends the results
    of each shard as a worker writes them, or None for a worker that fails."""
    from moe_dispatch import differential, snapshot

    shards = []

    class Worker:
        def __init__(self, command, stdout, **_):
            index = int(command[command.index("--shard") + 1].split("/")[0])
            self.code = 1 if shards[index] is None else 0
            if self.code:
                stdout.write("Traceback: the worker failed\n")
            else:
                out = pathlib.Path(command[command.index("--out") + 1])
                out.write_text(json.dumps(shards[index]))

        def wait(self):
            return self.code

    monkeypatch.setattr(differential.subprocess, "Popen", Worker)
    monkeypatch.setattr(snapshot, "_setup", lambda env=(): None)
    monkeypatch.setattr(sys, "path", list(sys.path))
    return shards


def test_main_reports_the_merged_results_of_its_workers(workers, capsys):
    from moe_dispatch import differential

    argv = ["--check", "--arch", "gfx942", "--jobs", "2"]
    workers += [
        _shard({"a": "a8w8_pt"}, known={"an entry": 1}, intended={"a design": 4}),
        _shard({"b": "a16w16"}, known={"an entry": 2}, intended={"a design": 1}),
    ]
    assert differential.main(argv) == 0
    out = capsys.readouterr().out
    assert "gfx942: 2 claimed by v2 (a16w16=1, a8w8_pt=1)" in out
    assert ", 0 problems\n" in out and "     3 an entry\n" in out
    assert "  5 claimed differing from legacy by design:\n         5 a design\n" in out
    workers[1] = _shard({"b": "a16w16"}, ["b [a16w16] log lines differ"])
    assert differential.main(argv) == 1
    out = capsys.readouterr().out
    assert ", 1 problems\n" in out and "\n  b [a16w16] log lines differ\n" in out


def test_main_fails_when_a_worker_fails(workers, capsys):
    from moe_dispatch import differential

    workers += [_shard({"a": "a8w8_pt"}), None]
    assert differential.main(["--check", "--arch", "gfx942", "--jobs", "2"]) == 1
    assert "worker 1 of 2 failed:\nTraceback: the worker failed\n" in (
        capsys.readouterr().out
    )


def _registered():
    from aiter.moev2 import paths

    return sorted(paths.registered())


def _path_supports_device(path_name, gfx=None):
    from aiter.jit.utils.chip_info import get_gfx_runtime
    from aiter.moev2 import paths

    path = paths.registered()[path_name]
    gfx = get_gfx_runtime() if gfx is None else gfx
    return not path.supported_archs or gfx in path.supported_archs


def test_gpu_differential_architecture_filter():
    assert _path_supports_device("a8w8_pt", "gfx950")
    assert not _path_supports_device("a8w8_pt", "gfx1201")


@pytest.mark.parametrize("path_name", _registered())
def test_outputs_match_legacy(path_name):
    import torch

    if os.environ.get("AITER_MOEV2_GPU_DIFFERENTIAL") != "1":
        pytest.skip(
            "manual: AITER_MOEV2_GPU_DIFFERENTIAL=1 (non-repeatable kernels, "
            "arch-specific cases)"
        )
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    if not _path_supports_device(path_name):
        pytest.skip(f"{path_name} does not support this GPU architecture")
    if path_name == "comm_fused":
        from aiter.jit.utils.chip_info import get_gfx_runtime

        if get_gfx_runtime() != "gfx950" or torch.cuda.device_count() < 8:
            pytest.skip("the comm_fused differential runs TP8 on gfx950")
    if path_name == "mega_moe_v2":
        from aiter.jit.utils.chip_info import get_gfx_runtime

        if get_gfx_runtime() != "gfx950" or torch.cuda.device_count() < 8:
            pytest.skip("the mega_moe_v2 differential runs EP8 on gfx950")
    if path_name == "mega_moe_gfx1250":
        pytest.skip(
            "no multi-GPU gfx1250 differential yet; the CPU gate is "
            "tests/test_moev2_mega_moe_gfx1250.py"
        )
    if path_name == "mega_moe_tp":
        from aiter.jit.utils.chip_info import get_gfx_runtime

        if get_gfx_runtime() != "gfx950" or torch.cuda.device_count() < 4:
            pytest.skip("the mega_moe_tp differential runs TP4 on gfx950")
    proc = subprocess.run(
        [
            sys.executable,
            str(_HERE / "moe_dispatch" / "gpu_differential.py"),
            "--path",
            path_name,
        ],
        cwd=_HERE.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout[-6000:] + proc.stderr[-3000:]
