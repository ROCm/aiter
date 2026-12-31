# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host-side dispatch caches of the GEMM wrappers must not change any answer.

* the batched mxfp8_32 heuristic memoised per M class picks exactly what the
  per-M heuristic picks;
* the mxscale bpreshuffle lookup's N/K pre-check answers like the padded-M walk
  and reports an untuned weight shape once;
* the nested call (gemm_a8w8_blockscale -> gemm_a8w8_blockscale_bpreshuffle)
  reaches the native body rather than the public spelling, which now routes
  when no output buffer is named, and a rebound module attribute still wins.
  The public spelling stays registered under its own name, so
  `torch.ops.aiter.gemm_a8w8_blockscale_bpreshuffle` and `_eager_body` are
  still there for callers that use them.
* the compiled cache distinguishes prefetch, split barrier and grid order
  for the same batched mxfp8_32 kernel name.

The heuristic, cache and routing checks run on CPU. The
numerical checks run on any GPU whose arch has the kernel and skip elsewhere.
"""

import itertools
import logging
from types import SimpleNamespace

import pytest
import torch

from aiter import dtypes
from aiter.ops import gemm_op_a8w8
from aiter.ops.flydsl import batched_gemm_a8w8_gfx1250 as bmm
from aiter.ops.gemm_op_common import find_padded_m_row

# DeepSeek-V4.1 projection shapes at TP4/TP8 plus generic ones; K = 576 is the
# ragged shared-expert down projection.
_MX32_NK = [
    (512, 7168),
    (1024, 7168),
    (2048, 7168),
    (7168, 576),
    (7168, 1024),
    (7168, 2048),
    (4096, 4096),
    (1536, 512),
]


def _mx32_ms():
    """Every M up to 1024 and, above it, each tile boundary +-1 of every
    candidate tile_m up to well past the M-block limit."""
    ms = set(range(1, 1025))
    params, _ = bmm._mx32_m_class_params()
    for tm, _sat in params:
        for j in range(1, 80):
            ms.update((tm * j - 1, tm * j, tm * j + 1))
    ms.update(range(1025, 20000, 97))
    return sorted(m for m in ms if m > 0)


@pytest.fixture
def mx32_pick(monkeypatch):
    def setup(cu_num):
        monkeypatch.setattr(bmm, "get_cu_num", lambda: cu_num)
        bmm.pick_bmm_mx32_kernel_name.cache_clear()

    yield setup
    bmm.pick_bmm_mx32_kernel_name.cache_clear()


def _exact_or_error(b, m, n, k, w32):
    try:
        return bmm._pick_bmm_mx32_kernel_name_exact.__wrapped__(b, m, n, k, w32)
    except RuntimeError as e:
        return type(e)


def _cached_or_error(b, m, n, k, w32):
    try:
        return bmm.pick_bmm_mx32_kernel_name(b, m, n, k, w32)
    except RuntimeError as e:
        return type(e)


@pytest.mark.parametrize("cu_num", [256, 64])
@pytest.mark.parametrize("b", [1, 2, 8])
@pytest.mark.parametrize("w32", [False, True])
def test_mx32_pick_by_m_class_matches_exact(mx32_pick, cu_num, b, w32):
    mx32_pick(cu_num)
    ms = _mx32_ms()
    for n, k in _MX32_NK:
        # Ascending and descending M so each M class is first filled from both
        # of its ends.
        for m in itertools.chain(ms, reversed(ms)):
            assert _cached_or_error(b, m, n, k, w32) == _exact_or_error(
                b, m, n, k, w32
            ), (b, m, n, k, w32, cu_num)
    # A few hundred classes per weight shape, not one entry per M.
    assert len(bmm._MX32_PICK_BY_M_CLASS) < len(_MX32_NK) * len(ms) // 4


@pytest.mark.parametrize(
    "batch, m, n, k, expected",
    [
        (1, 6144, 32768, 1280, "nb2_sk1_cm1_cn4"),
        (1, 6144, 5120, 2304, "nb2_sk1_cm1_cn4"),
        (1, 6144, 5120, 3840, "nb2_sk1_cm1_cn4"),
        (1, 3072, 5120, 8192, "nb2_sk1_cm1_cn4"),
        (1, 4096, 5120, 8192, "nb4_sk1_cm1_cn4"),
        (8, 2048, 1024, 4096, "nb2_sk1_cm1_cn4"),
        (8, 3072, 1024, 4096, "nb4_sk1_cm1_cn4"),
        (8, 6144, 1024, 4096, "nb4_sk1_cm1_cn4"),
        (1, 6144, 5120, 8192, "nb4_sk1_cm1_cn4"),
        (1, 6144, 5120, 4224, "nb4_sk1_cm1_cn4"),
        (1, 1024, 5120, 8192, None),
        (1, 6144, 5120, 576, None),
        (1, 6144, 4608, 1280, None),
        (1, 8192, 4608, 5120, "nb4_sk1_cm4_cn2"),
    ],
)
def test_mx32_compute_buffers(monkeypatch, batch, m, n, k, expected):
    """Check the 256x256 buffer policy and the generic fallback gates."""
    monkeypatch.setattr(bmm, "get_cu_num", lambda: 256)
    name = bmm.pick_bmm_mx32_compute_kernel_name.__wrapped__(batch, m, n, k)
    if expected is None:
        assert name is None
    else:
        assert name.endswith(f"t256x256x128_mw2_nw2_{expected}")
        assert bmm.fused_quant_kernel_ok(name, n=n, w_scale_32x32=True)


def test_mx32_parse_cache_returns_private_copies():
    name = bmm.bmm_mx32_kernel_name(64, 128, 256, 2, 2, 3)
    first = bmm.parse_bmm_mx32_kernel_name(name)
    first["tile_m"] = -1
    assert bmm.parse_bmm_mx32_kernel_name(name)["tile_m"] == 64
    assert bmm.parse_bmm_mx32_kernel_name("not_a_kernel") is None


def test_mx32_kernel_name_suffixes():
    from aiter.ops.flydsl import mxfp8_bpreshuffle_gemm_gfx1250 as dense

    suffix = "t64x128x256_mw2_nw2_nb3_sk1_cm1_cn1"
    batched = bmm.bmm_mx32_kernel_name(64, 128, 256, 2, 2, 3)
    generic = f"{dense.MX32_WMMA_NAME_PREFIX}_{suffix}"
    compute = f"{dense.MX32_COMPUTE_WMMA_NAME_PREFIX}_{suffix}"
    parse32 = dense.parse_mxfp8_32_wmma_kernel_name
    assert parse32(generic + "_aspre")["a_scale_preshuffled"]
    assert parse32(compute + "_l2pf_aspre")["l2_prefetch"]
    assert parse32(compute + "_aspre_l2pf") is None
    for tail in ("_pl", "_l2pf", "_pf3", "_nm_pf1", "_pf0_pf2", "_fm9", "_fm4_fm4"):
        assert bmm.parse_bmm_mx32_kernel_name(batched + tail) is None
        assert parse32(generic + tail) is None


def _launcher_params():
    import inspect

    from aiter.ops.flydsl.kernels.gemm_a8w8_gfx1250 import launch_gemm_a8w8

    return list(inspect.signature(launch_gemm_a8w8.func).parameters)


def test_launcher_forwards_every_parameter_to_the_builder():
    """launch_gemm_a8w8 is a thin wrapper over build_gemm_a8w8_task: a launcher
    parameter the builder also takes must be passed
    on by name, or the launch silently runs the builder's default."""
    import ast
    import inspect
    import textwrap

    from aiter.ops.flydsl.kernels import gemm_a8w8_gfx1250 as kernel

    tree = ast.parse(textwrap.dedent(inspect.getsource(kernel.launch_gemm_a8w8.func)))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", "") == "build_gemm_a8w8_task"
    ]
    assert len(calls) == 1
    passed = {kw.arg: kw.value for kw in calls[0].keywords}
    shared = set(inspect.signature(kernel.build_gemm_a8w8_task).parameters) & set(
        _launcher_params()
    )
    assert {"next_tile_prefetch", "wmma_in_barrier", "n_major"} <= shared
    assert shared <= set(passed), sorted(shared - set(passed))
    for name in shared:
        assert isinstance(passed[name], ast.Name) and passed[name].id == name, name


@pytest.fixture
def captured_launch(monkeypatch):
    """The host runners end in ``_run_compiled``: keep the positional arguments
    of the gemm_a8w8_launcher launch, which bind to launch_gemm_a8w8's
    parameters by position."""
    seen = []

    def run_compiled(exe, *args, specialization_key=None):
        seen.append((args, specialization_key))

    monkeypatch.setattr(bmm, "_lazy_import", lambda: None)
    monkeypatch.setattr(bmm, "_check_e8m0", lambda *a, **k: None)
    monkeypatch.setattr(bmm, "_ptr_arg", lambda t: None)
    monkeypatch.setattr(bmm, "_fx", SimpleNamespace(Stream=lambda s: None))
    monkeypatch.setattr(bmm, "_run_compiled", run_compiled)
    monkeypatch.setattr(bmm, "get_gfx", lambda: "gfx1250")
    monkeypatch.setattr(bmm, "get_gfx_runtime", lambda: "gfx1250")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: None)
    return seen


def _bound(args):
    """Parameter name -> positional argument; a launch may stop before the
    trailing defaulted parameters."""
    params = _launcher_params()
    assert len(args) <= len(params), (len(args), params)
    return dict(zip(params, args))


def _run_meta_mx32(name, m, n, k):
    b = 1
    fp8 = torch.float8_e4m3fn
    bmm.run_bmm_a8w8_mxfp8_32_gfx1250(
        torch.empty(m, b, k, dtype=fp8, device="meta"),
        torch.empty(b, n, k, dtype=fp8, device="meta"),
        torch.empty(m, b, k // 32, dtype=torch.uint8, device="meta"),
        torch.empty(b, n // 32, k // 32, dtype=torch.uint8, device="meta"),
        torch.empty(m, b, n, dtype=torch.bfloat16, device="meta"),
        kernel_name=name,
        w_scale_32x32=True,
    )


def test_bmm_mx32_launch_binds_row_schedule(captured_launch, monkeypatch):
    schedule = (bmm.NextTilePrefetch.PARTIAL, 3, True)
    monkeypatch.setattr(bmm, "_mx32_pipeline", lambda *args: schedule)
    name = bmm.bmm_mx32_kernel_name(64, 128, 256, 2, 2, 3)
    _run_meta_mx32(name, 64, 256, 1024)
    args, key = captured_launch[-1]
    bound = _bound(args)
    assert (
        (bound["next_tile_prefetch"], bound["wmma_in_barrier"], bound["n_major"])
        == key[-3:]
        == schedule
    )
    assert bound["fuse_act_mul"] is False and bound["act_limit"] == 0.0
    assert bound["gate_up"] is False and bound["swiglu_limit"] == 0.0
    assert bound["swiglu_oai"] is False
    assert (bound["k_pipe"], bound["b_nt"]) == (0, False)
    assert (bound["tile_m"], bound["tile_n"], bound["tile_k"]) == (64, 128, 256)


def test_bmm_mx32_row_schedule_cache(captured_launch, monkeypatch):
    """The same kernel name can select different grids as M changes."""
    monkeypatch.setattr(bmm, "get_cu_num", lambda: 256)
    name = bmm.bmm_mx32_kernel_name(128, 128, 256, 2, 2, 4)
    for m in (480, 128, 480, 1025):
        _run_meta_mx32(name, m, 5120, 2304)

    first, second, repeated, prefill = captured_launch
    assert first[1] == repeated[1]
    assert first[1][:-3] == second[1][:-3] == prefill[1]
    assert first[1][-3:] == (bmm.NextTilePrefetch.NEXT_K_STEP, 8, True)
    assert second[1][-3:] == (bmm.NextTilePrefetch.NEXT_K_STEP, 8, False)
    assert "next_tile_prefetch" not in _bound(prefill[0])


def test_mx32_tuned_schedule(captured_launch, monkeypatch):
    """Tuned grid order and prefetch override the policy without changing its fence."""
    monkeypatch.setattr(bmm, "get_cu_num", lambda: 256)
    tile = (128, 128, 256, 2, 2, 4)
    for mode in bmm.NextTilePrefetch:
        for n_major in (False, True):
            name = bmm.bmm_mx32_kernel_name(
                *tile, next_tile_prefetch=mode, n_major=n_major
            )
            assert name.endswith(f"_pf{mode.value}" + ("_nm" if n_major else ""))
            _run_meta_mx32(name, 480, 5120, 2304)
            args, key = captured_launch[-1]
            assert args[-3:] == key[-3:] == (mode, 8, n_major)
    assert len({key for _, key in captured_launch}) == 6

    # With just a grid override, keep the selected prefetch or the kernel default.
    name = bmm.bmm_mx32_kernel_name(*tile, n_major=True)
    _run_meta_mx32(name, 128, 5120, 2304)
    assert captured_launch[-1][1][-3:] == (bmm.NextTilePrefetch.NEXT_K_STEP, 8, True)
    _run_meta_mx32(name, 2048, 5120, 2304)
    assert captured_launch[-1][1][-3:] == (None, 0, True)


def test_mx32_tuned_barrier(captured_launch, monkeypatch):
    """An explicit zero disables the split even when the heuristic picks eight."""
    monkeypatch.setattr(bmm, "get_cu_num", lambda: 256)
    tile = (128, 128, 256, 2, 2, 4)
    for count in range(9):
        name = bmm.bmm_mx32_kernel_name(*tile, wmma_in_barrier=count)
        assert name.endswith(f"_fm{count}")
        _run_meta_mx32(name, 480, 5120, 2304)
        args, key = captured_launch[-1]
        assert args[-3:] == key[-3:] == (bmm.NextTilePrefetch.NEXT_K_STEP, count, True)
    assert len({key for _, key in captured_launch}) == 9

    # No automatic prefetch or grid order for this larger problem.
    _run_meta_mx32(bmm.bmm_mx32_kernel_name(*tile) + "_fm4", 2048, 5120, 2304)
    assert captured_launch[-1][1][-3:] == (None, 4, False)


def test_mx32_tuned_schedule_constraints():
    name = bmm.bmm_mx32_kernel_name(64, 64, 512, 2, 2, 4)
    assert bmm.fused_quant_kernel_ok(name + "_pd2_pf0_nm", w_scale_32x32=True)
    assert not bmm.fused_quant_kernel_ok(name + "_pd2_pf1", w_scale_32x32=True)
    assert bmm.fused_quant_kernel_ok(name + "_pd2_fm4", w_scale_32x32=True)
    assert not bmm.fused_quant_kernel_ok(name + "_fm5", w_scale_32x32=True)
    single = name.replace("_nb4", "_nb1")
    assert not bmm.fused_quant_kernel_ok(single + "_fm1", w_scale_32x32=True)
    for cluster in ("_cm1_cn2", "_cm2_cn1"):
        base = name.replace("_cm1_cn1", cluster)
        assert bmm.fused_quant_kernel_ok(base + "_pf1", w_scale_32x32=True)
        for tail in ("_nm", "_pf2"):
            assert not bmm.fused_quant_kernel_ok(base + tail, w_scale_32x32=True)


def test_mx32_barrier_budget(monkeypatch):
    monkeypatch.setattr(bmm, "get_cu_num", lambda: 256)
    for tile_m, buffers, expected in (
        (32, 3, 2),
        (64, 3, 4),
        (128, 3, 4),
        (128, 4, 8),
        (192, 3, 4),
        (256, 3, 8),
    ):
        name = bmm.bmm_mx32_kernel_name(tile_m, 128, 256, 2, 2, buffers)
        cfg = bmm.parse_bmm_mx32_kernel_name(name)
        assert bmm._mx32_pipeline(cfg, 1, 64, 256, 2048) == (
            bmm.NextTilePrefetch.NEXT_K_STEP,
            expected,
            False,
        )
    tall = bmm.bmm_mx32_kernel_name(256, 128, 256, 2, 2, 3)
    cfg = bmm.parse_bmm_mx32_kernel_name(tall)
    assert bmm._mx32_pipeline(cfg, 1, 64, 256, 1280)[1] == 4


def test_mx32_batched_grid_order(monkeypatch):
    monkeypatch.setattr(bmm, "get_cu_num", lambda: 256)
    name = bmm.bmm_mx32_kernel_name(128, 128, 256, 2, 2, 3)
    cfg = bmm.parse_bmm_mx32_kernel_name(name)
    assert bmm._mx32_pipeline(cfg, 1, 512, 1024, 4096)[2] is False
    assert bmm._mx32_pipeline(cfg, 8, 512, 1024, 4096)[2] is True
    assert bmm._mx32_pipeline(cfg, 8, 513, 1024, 4096) == ()
    assert bmm._mx32_pipeline(cfg, 1, 768, 5120, 2304)[2] is True
    tall = bmm.bmm_mx32_kernel_name(192, 128, 256, 2, 2, 3)
    cfg = bmm.parse_bmm_mx32_kernel_name(tall)
    assert bmm._mx32_pipeline(cfg, 1, 768, 5120, 2304)[2] is False


def _build_mx32(**overrides):
    from aiter.ops.flydsl.kernels.gemm_a8w8_gfx1250 import build_gemm_a8w8_task

    args = {
        "tile_m": 64,
        "tile_n": 128,
        "tile_k": 256,
        "m_warp": 2,
        "n_warp": 2,
        "out_is_f16": 0,
        "num_buffers": 3,
        "cluster_m": 1,
        "cluster_n": 1,
        "is_mxscale": True,
        "block_size": 32,
        "batched": True,
        "b_scale_32x32": True,
    }
    return build_gemm_a8w8_task(**(args | overrides))


@pytest.mark.parametrize(
    "options, error",
    [
        ({"next_tile_prefetch": 3}, "NextTilePrefetch"),
        ({"wmma_in_barrier": -1}, "wmma_in_barrier"),
        ({"tile_m": 32, "wmma_in_barrier": 5}, "wmma_in_barrier"),
        ({"tile_m": 128, "wmma_in_barrier": 9}, "wmma_in_barrier"),
        ({"tile_m": 96, "k_pipe": 2, "next_tile_prefetch": 1}, "k_pipe"),
        ({"num_buffers": 1, "next_tile_prefetch": 2}, "two LDS buffers"),
        ({"cluster_n": 2, "next_tile_prefetch": 2}, "LDS reuse"),
        ({"inline_task": True, "n_major": True}, "n_major"),
        ({"cluster_n": 2, "n_major": True}, "n_major"),
    ],
)
def test_mx32_invalid_row_schedule(options, error):
    with pytest.raises(ValueError, match=error):
        _build_mx32(**options)


def test_mx32_independent_pipeline_controls(monkeypatch):
    from aiter.ops.flydsl.kernels import gemm_a8w8_gfx1250 as kernel

    monkeypatch.setattr(kernel, "get_rocm_arch", lambda: "gfx1250")
    # An omitted prefetch mode keeps the original decision for each tile.
    assert "_pf0_fm4" in _build_mx32(wmma_in_barrier=4)[2]
    assert "_pf1_fm4" in _build_mx32(tile_m=96, wmma_in_barrier=4)[2]
    assert "_pd2_pf0_fm4" in _build_mx32(tile_m=96, k_pipe=2, wmma_in_barrier=4)[2]
    assert _build_mx32(n_major=True)[2].endswith("_nm")
    _, _, name, _ = _build_mx32(
        fuse_quant_out=True,
        fuse_act_mul=True,
        b_nt=True,
        next_tile_prefetch=bmm.NextTilePrefetch.NEXT_K_STEP,
        wmma_in_barrier=4,
    )
    assert "_bnt_pf2_fm4" in name


@pytest.mark.parametrize("suffix", ["", "_pf2_fm1_nm"])
def test_gate_up_launch_binds_fuse_act_mul(captured_launch, suffix):
    n2, k, m = 4608, 5120, 8
    fp8 = torch.float8_e4m3fn
    name = "flydsl_bmm_mxfp8_32_wmma_t16x64x1024_mw1_nw4_nb3_sk1_cm1_cn1"
    bmm._launch_gate_up_silu_mxfp8_32_kernel(
        torch.empty(m, k, dtype=fp8, device="meta"),
        torch.empty(n2, k, dtype=fp8, device="meta"),
        torch.empty(m, k // 32, dtype=torch.uint8, device="meta"),
        torch.empty(n2 // 32, k // 32, dtype=torch.uint8, device="meta"),
        torch.empty(m, n2 // 2, dtype=fp8, device="meta"),
        torch.empty(m, n2 // 64, dtype=torch.uint8, device="meta"),
        10.0,
        name + suffix,
    )
    args, key = captured_launch[-1]
    bound = _bound(args)
    assert bound["fuse_act_mul"] is True and bound["act_limit"] == 10.0
    assert bound["fuse_quant_out"] is True
    # The interleaved gate/up epilogue of the shared experts is a different
    # mode: this launch leaves it off.
    assert bound["gate_up"] is False and bound["swiglu_limit"] == 0.0
    assert bound["swiglu_oai"] is False
    if suffix:
        assert args[-3:] == key[-3:] == (bmm.NextTilePrefetch.NEXT_K_STEP, 1, True)
    else:
        assert "next_tile_prefetch" not in bound


def test_mxfp8_32_launch_uses_default_schedule(monkeypatch):
    """The generic 2-D runner leaves the batched schedule at its default."""
    from aiter.ops.flydsl import mxfp8_bpreshuffle_gemm_gfx1250 as dense

    seen = []

    def run_compiled(exe, *args, specialization_key=None):
        seen.append(args)

    monkeypatch.setattr(dense, "_lazy_import", lambda: None)
    monkeypatch.setattr(dense, "_ptr_arg", lambda t: None)
    monkeypatch.setattr(dense, "_fx", SimpleNamespace(Stream=lambda s: None))
    monkeypatch.setattr(dense, "_run_compiled", run_compiled)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: None)
    m, n, k = 64, 256, 1024
    fp8 = torch.float8_e4m3fn
    name = f"{dense.MX32_WMMA_NAME_PREFIX}_t64x128x256_mw2_nw2_nb3_sk1_cm1_cn1"
    dense._run_mxfp8_bpreshuffle_gemm_a8_gfx1250(
        torch.empty(m, k, dtype=fp8, device="meta"),
        torch.empty(n, k, dtype=fp8, device="meta"),
        torch.empty(m, k // 32, dtype=torch.float8_e8m0fnu, device="meta"),
        torch.empty(n // 32, k // 32, dtype=torch.float8_e8m0fnu, device="meta"),
        torch.empty(m, n, dtype=torch.bfloat16, device="meta"),
        64,
        128,
        256,
        kernel_name=name,
        num_buffers=3,
        scale_block=32,
        w_scale_32x32=True,
    )
    bound = _bound(seen[-1])
    assert "next_tile_prefetch" not in bound
    assert bound["is_mxscale"] is True and bound["block_size"] == 32
    assert bound["fuse_quant_out"] is False and bound["batched"] is False
    assert (bound["k_pipe"], bound["b_nt"]) == (0, False)
    assert bound["gate_up"] is False and bound["swiglu_limit"] == 0.0
    assert bound["swiglu_oai"] is False
    assert bound["fuse_act_mul"] is False and bound["act_limit"] == 0.0
    assert (bound["tile_m"], bound["tile_n"], bound["tile_k"]) == (64, 128, 256)


def test_shared_expert_gate_up_launch_binds_gate_up(monkeypatch):
    """SharedExperts._gate_up launches the A8W8 kernel with the interleaved
    gate/up epilogue. Its positional arguments end at ``swiglu_oai``."""
    from aiter.ops.flydsl import shared_expert
    from aiter.ops.flydsl.kernels import tensor_shim

    seen = []

    def run_compiled(exe, *args, specialization_key=None):
        seen.append(args)

    monkeypatch.setattr(tensor_shim, "_run_compiled", run_compiled)
    monkeypatch.setattr(tensor_shim, "ptr_arg", lambda t, dtype=None: None)
    monkeypatch.setattr(tensor_shim, "current_stream_arg", lambda device=None: None)
    m, k, n = 8, 512, 1024
    fp8, u8 = torch.float8_e4m3fn, torch.uint8
    meta = lambda *shape, dt=fp8: torch.empty(*shape, dtype=dt, device="meta")
    experts = SimpleNamespace(
        x=meta(m, k),
        x_scale=meta(m, k // 32, dt=u8),
        w1=meta(1, n, k),
        w1_scale=meta(1, n // 32, k // 32, dt=u8),
        a2=meta(1, m, n // 2),
        a2_scale=meta(1, m, n // 64, dt=u8),
        w_scale_1x32=False,
    )
    shared_expert.SharedExperts._gate_up(experts, 0, 7.0, True)
    bound = _bound(seen[-1])
    assert bound["gate_up"] is True and bound["swiglu_oai"] is True
    assert bound["swiglu_limit"] == 7.0
    assert bound["fuse_quant_out"] is True
    assert (bound["k_pipe"], bound["b_nt"]) == (0, False)
    assert bound["is_mxscale"] is True and bound["block_size"] == 32
    assert bound["split_k"] == 1 and bound["batched"] is False
    assert bound["batch"] == 1 and bound["b_scale_32x32"] is True
    assert (bound["tile_m"], bound["tile_n"], bound["tile_k"]) == (64, 128, 128)
    assert "fuse_act_mul" not in bound and "next_tile_prefetch" not in bound


@pytest.fixture
def mxscale_table(monkeypatch):
    table = {
        ("gfx1250", 256, 64, 7168, 1024, "32x32"): {"kernelName": "m64"},
        ("gfx1250", 256, 256, 7168, 1024, "32x32"): {"kernelName": "m256"},
        ("gfx1250", 256, 128, 2048, 7168, "1x32"): {"kernelName": "m128"},
    }
    monkeypatch.setattr(gemm_op_a8w8, "get_gfx", lambda: "gfx1250")
    monkeypatch.setattr(gemm_op_a8w8, "get_cu_num", lambda: 256)
    monkeypatch.setattr(gemm_op_a8w8, "_load_mxscale_bpreshuffle_tuned", lambda: table)
    monkeypatch.setattr(gemm_op_a8w8, "_MXSCALE_UNTUNED_REPORTED", set())
    gemm_op_a8w8._mxscale_bpreshuffle_tuned_nk.cache_clear()
    gemm_op_a8w8.get_mxscale_bpreshuffle_config.cache_clear()
    yield table
    gemm_op_a8w8._mxscale_bpreshuffle_tuned_nk.cache_clear()
    gemm_op_a8w8.get_mxscale_bpreshuffle_config.cache_clear()


def test_mxscale_config_precheck_matches_padded_walk(mxscale_table):
    shapes = [(7168, 1024, "32x32"), (2048, 7168, "1x32"), (2048, 7168, "32x32")]
    shapes += [(4096, 4096, "32x32")]
    for (n, k, block), m in itertools.product(shapes, range(1, 1100)):
        want, _ = find_padded_m_row(
            mxscale_table,
            lambda pm, n=n, k=k, block=block: ("gfx1250", 256, pm, n, k, block),
            m,
            n,
            k,
        )
        assert gemm_op_a8w8.get_mxscale_bpreshuffle_config(m, n, k, block) == want


@pytest.mark.parametrize("tile_m", [128, 256])
@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_mxscale_compute_row_requires_full_m_tile(mxscale_table, tile_m, offset):
    row = {
        "libtype": "flydsl",
        "kernelName": (
            "flydsl_mxfp8_128_bpreshuffle_compute_wmma_"
            f"t{tile_m}x128x128_mw2_nw2_nb4_sk1_cm1_cn4"
        ),
    }
    mxscale_table.clear()
    for tuned_m in (tile_m, 2 * tile_m):
        mxscale_table[("gfx1250", 256, tuned_m, 7168, 8192, "128x128")] = row
    m = tile_m + offset
    # All three cases really hit a row: below the tile must be rejected,
    # exactly one tile and a legal partial second tile must retain the hit.
    found, _ = find_padded_m_row(
        mxscale_table,
        lambda pm: ("gfx1250", 256, pm, 7168, 8192, "128x128"),
        m,
        7168,
        8192,
    )
    assert found is row
    expected = None if offset < 0 else row
    assert (
        gemm_op_a8w8.get_mxscale_bpreshuffle_config(m, 7168, 8192, "128x128")
        is expected
    )


@pytest.mark.parametrize("libtype", [None, "opus", "triton"])
def test_mxscale_compute_guard_only_applies_to_flydsl_rows(mxscale_table, libtype):
    # A lookup-only row need not describe a backend. Even a compute-looking
    # name must not apply a FlyDSL safety rule to another backend's row.
    row = {
        "kernelName": (
            "flydsl_mxfp8_128_bpreshuffle_compute_wmma_"
            "t128x128x128_mw2_nw2_nb4_sk1_cm1_cn4"
        )
    }
    if libtype is not None:
        row["libtype"] = libtype
    mxscale_table.clear()
    mxscale_table[("gfx1250", 256, 128, 7168, 8192, "128x128")] = row
    assert gemm_op_a8w8.get_mxscale_bpreshuffle_config(65, 7168, 8192, "128x128") is row


@pytest.mark.parametrize(
    "kernel_name",
    [
        "flydsl_mxfp8_128_bpreshuffle_wmma_t128x128x128_mw2_nw2_nb4_sk1_cm1_cn4",
        "other_flydsl_kernel",
    ],
)
def test_mxscale_noncompute_rows_keep_padded_lookup(mxscale_table, kernel_name):
    row = {"libtype": "flydsl", "kernelName": kernel_name}
    mxscale_table.clear()
    mxscale_table[("gfx1250", 256, 128, 7168, 8192, "128x128")] = row
    assert gemm_op_a8w8.get_mxscale_bpreshuffle_config(65, 7168, 8192, "128x128") is row


@pytest.mark.parametrize(
    "m,n,k,suffix,expected",
    [
        (6144, 1536, 5120, "nb4_sk1_cm4_cn3", (192, 4, 4, 3)),
        (5120, 1792, 5120, "nb4_sk1_cm4_cn4", (192, 4, 3, 1)),
        (12288, 4608, 5120, "nb2_sk1_cm2_cn2", (256, 4, 4, 2)),
        (10496, 5120, 8192, "nb4_sk1_cm4_cn2", (256, 4, 1, 4)),
        (4224, 32768, 1280, "nb2_sk1_cm4_cn4_ps2_cv_rn", (256, 2, 1, 4)),
    ],
)
def test_mx32_padded_compute_grid(
    mxscale_table, monkeypatch, m, n, k, suffix, expected
):
    """Recheck the actual grid without changing an exact match or its timing."""
    monkeypatch.setattr(bmm, "get_cu_num", lambda: 256)
    name = f"{bmm.MX32_COMPUTE_WMMA_NAME_PREFIX}_t256x256x128_mw2_nw2_{suffix}"
    row = {
        "libtype": "flydsl",
        "kernelId": "bmm",
        "splitK": 1,
        "kernelName": name,
        "us": 12,
    }
    mxscale_table[("gfx1250", 256, 8192, n, k, "32x32")] = row
    lookup = gemm_op_a8w8.get_mxscale_bpreshuffle_config
    selected = lookup(m, n, k, "32x32")
    tm, nb, cm, cn = expected
    assert selected["kernelName"] == bmm._bmm_mx32_compute_name(nb, cm, cn, tm)
    assert "us" not in selected
    assert lookup(m, n, k, "32x32") is selected
    assert lookup(8192, n, k, "32x32") is row
    assert row["kernelName"] == name and row["us"] == 12


@pytest.mark.parametrize(
    "m,n,k,retile",
    [
        (2304, 5120, 8192, False),
        (2305, 5120, 8192, True),
        (2816, 5120, 4096, False),
        (3072, 5120, 8192, True),
        (3073, 5120, 8192, False),
        (2688, 4608, 5120, False),
        (2689, 4608, 5120, True),
        (3584, 4608, 5120, True),
        (3585, 4608, 5120, False),
    ],
)
def test_mx32_padded_192_grid(mx32_pick, m, n, k, retile):
    """A 256-row tile can avoid a second wave on either dispatch path."""
    mx32_pick(256)
    tuned = bmm._bmm_mx32_compute_name(4, 2, 2, tile_m=192)
    selected = bmm.resolve_padded_mx32_compute_name(tuned, m, n, k, 4096, 256)
    if not retile:
        assert selected == tuned
    elif n == 5120:
        assert selected == bmm._bmm_mx32_compute_name(2, 1, 4)
    else:
        assert selected == bmm.pick_bmm_mx32_kernel_name(1, m, n, k, True)


@pytest.mark.parametrize(
    "m,n,padded_m,expected",
    [
        (2560, 32768, 4096, 1),
        (3841, 32768, 4096, 4),
        (6144, 32768, 8192, 2),
        (8191, 32768, 8192, 4),
        (8193, 32768, 8192, 1),
        (9216, 32768, 8192, 2),
        (9728, 32768, 8192, 4),
        (10240, 32768, 8192, 4),
        (17408, 32768, 8192, 4),
        (12288, 4096, 16384, 4),
    ],
)
def test_mx32_padded_persistent_grid(mx32_pick, m, n, padded_m, expected):
    """Reduce N tiles per CTA on a shrunken grid or a half-full final wave."""
    mx32_pick(256)
    prefix = bmm._bmm_mx32_compute_name(2, 4, 4)
    tuned = prefix + "_ps4_cv_rn"
    selected = bmm.resolve_padded_mx32_compute_name(tuned, m, n, 1280, padded_m, 256)
    if expected == 1:
        assert selected == bmm._bmm_mx32_compute_name(2, 1, 4)
    else:
        assert selected == f"{prefix}_ps{expected}_cv_rn"


@pytest.mark.parametrize(
    "m,expected",
    [
        (6144, "t192x256x128_mw2_nw2_nb4_sk1_cm4_cn3"),
        (6656, "t256x256x128_mw2_nw2_nb4_sk1_cm4_cn3"),
        (7680, "t192x256x128_mw2_nw2_nb4_sk1_cm2_cn2_mr2"),
        (8191, "t256x256x128_mw2_nw2_nb4_sk1_cm4_cn3"),
    ],
)
def test_mx32_padded_cluster_pairs(m, expected):
    """Only a grid with even rows and columns can use a 2x2 cluster."""
    tuned = bmm._bmm_mx32_compute_name(4, 4, 3)
    selected = bmm.resolve_padded_mx32_compute_name(tuned, m, 1536, 5120, 8192, 256)
    assert selected == f"{bmm.MX32_COMPUTE_WMMA_NAME_PREFIX}_{expected}"


@pytest.mark.parametrize(
    "m,k,cluster_m,expected",
    [
        (8704, 8192, 4, "cm2_cn2_mr2"),
        (9216, 8192, 4, "cm4_cn2_mr4"),
        (9216, 8192, 2, "cm2_cn2_mr2"),
        (10240, 8192, 4, "cm4_cn2"),
        (8704, 4096, 4, "cm4_cn2"),
    ],
)
def test_mx32_capped_m_run(m, k, cluster_m, expected):
    """Shorten a long-K run only when the grid cannot split in eights."""
    prefix = f"{bmm.MX32_COMPUTE_WMMA_NAME_PREFIX}_t256x256x128_mw2_nw2_nb4_sk1_"
    name = bmm.resolve_padded_mx32_compute_name(
        prefix + f"cm{cluster_m}_cn2", m, 5120, k, padded_m=8192, cu=256
    )
    assert name == prefix + expected


def test_mxscale_untuned_reported_once_per_weight_shape(mxscale_table, monkeypatch):
    warnings = []
    monkeypatch.setattr(
        gemm_op_a8w8.logger, "warning", lambda msg, *a, **kw: warnings.append(msg)
    )
    for m in range(1, 300):
        assert (
            gemm_op_a8w8.get_mxscale_bpreshuffle_config(m, 4096, 4096, "32x32") is None
        )
        assert (
            gemm_op_a8w8.get_mxscale_bpreshuffle_config(m, 4096, 4096, "1x32") is None
        )
    assert len(warnings) == 2
    assert all("untuned" in w for w in warnings)


def test_blockscale_bpreshuffle_nested_body_and_rebind(monkeypatch):
    calls = []

    def body(XQ, WQ, x_scale, w_scale, dtype=dtypes.bf16, out=None):
        calls.append((x_scale.dtype, w_scale.dtype))
        return torch.zeros(XQ.shape[0], WQ.shape[0], dtype=dtype)

    # The public spelling stays registered under its own name -- the guard sits
    # on it, not on the native body, so `torch.ops.aiter.<this name>` and
    # `_eager_body` both survive the routing split.
    op = gemm_op_a8w8.gemm_a8w8_blockscale_bpreshuffle
    assert op._eager_body.__name__ == "gemm_a8w8_blockscale_bpreshuffle"

    # The nested group32 call targets the native body rather than the public
    # spelling: with no buffer named the public one routes, and a provider
    # serving it here would be a second dispatch of the op we are inside.
    monkeypatch.setattr(gemm_op_a8w8, "_gemm_a8w8_blockscale_bpreshuffle_native", body)
    x = torch.zeros(4, 64, dtype=dtypes.fp8)
    w = torch.zeros(32, 64, dtype=dtypes.fp8)
    xs = torch.zeros(4, 2, dtype=torch.uint8)
    ws = torch.zeros(1, 2, dtype=torch.uint8)
    y = gemm_op_a8w8.gemm_a8w8_blockscale(x, w, xs, ws, isBpreshuffled=True)
    assert y.shape == (4, 32)
    assert calls == [(dtypes.fp8_e8m0, dtypes.fp8_e8m0)]

    rebound = []

    def patched(XQ, WQ, x_scale, w_scale, dtype=dtypes.bf16, out=None):
        rebound.append(True)
        return torch.ones(XQ.shape[0], WQ.shape[0], dtype=dtype)

    monkeypatch.setattr(
        gemm_op_a8w8, "_gemm_a8w8_blockscale_bpreshuffle_native", patched
    )
    y = gemm_op_a8w8.gemm_a8w8_blockscale(x, w, xs, ws, isBpreshuffled=True)
    assert rebound == [True] and len(calls) == 1
    assert bool((y == 1).all())


def _gpu():
    return torch.cuda.is_available()


@pytest.mark.skipif(not _gpu(), reason="needs a GPU")
@pytest.mark.parametrize("m", [1, 37, 512, 1758])
@pytest.mark.parametrize("n,k", [(7168, 1024), (2048, 7168)])
@pytest.mark.parametrize("w_rows", [1, 32])
def test_blockscale_bpreshuffle_nested_matches_op(m, n, k, w_rows):
    from aiter import benchmark_data_init as bench_init
    from aiter.ops.flydsl.batched_gemm_a8w8 import bmm_a8w8_mxfp8_supported
    from aiter.ops.shuffle import shuffle_weight

    if not bmm_a8w8_mxfp8_supported(f"{w_rows}x32"):
        pytest.skip(f"no group32 {w_rows}x32 bpreshuffle GEMM on this arch")
    gen = bench_init.make_generator(0)
    x = bench_init.fill_fp8((m, k), "uniform", gen, dtype=dtypes.fp8)
    w = bench_init.fill_fp8((n, k), "uniform", gen, dtype=dtypes.fp8)
    xs = bench_init.fill_scale_e8m0((m, k // 32), "auto", gen).view(dtypes.fp8_e8m0)
    ws = bench_init.fill_scale_e8m0((-(-n // w_rows), k // 32), "auto", gen).view(
        dtypes.fp8_e8m0
    )
    w_shuf = shuffle_weight(w, layout=(16, 16))
    nested = gemm_op_a8w8.gemm_a8w8_blockscale(
        x, w_shuf, xs, ws, dtypes.bf16, isBpreshuffled=True
    )
    via_op = torch.ops.aiter.gemm_a8w8_blockscale_bpreshuffle(
        x, w_shuf, xs, ws, dtypes.bf16
    )
    assert torch.equal(nested, via_op)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(pytest.main([__file__, "-v"]))
