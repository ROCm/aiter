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
* the mxfp8_32 kernelName suffix ``_pl`` (batched and 2-D) is the only switch
  of the software-pipelined K loop: a name without it, including every such
  row of the shipped tuned tables, runs the single-fence loop, and the kernel
  rejects ``_pl``, or any value other than 0 / 1, where that loop does not
  apply.

The first two, the ``_pl`` checks and the routing contract run on CPU; the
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


def test_mx32_pl_suffix_round_trip():
    from aiter.ops.flydsl import mxfp8_bpreshuffle_gemm_gfx1250 as dense

    name = bmm.bmm_mx32_kernel_name(192, 128, 256, 2, 2, 3)
    plain = bmm.parse_bmm_mx32_kernel_name(name)
    piped = bmm.parse_bmm_mx32_kernel_name(name + "_pl")
    assert (plain.pop("pipelined"), piped.pop("pipelined")) == (0, 1)
    assert plain == piped
    assert bmm.parse_bmm_mx32_kernel_name(name + "_pl_pl") is None
    # _pl is the last suffix: a name with anything after it is not one of ours.
    assert bmm.parse_bmm_mx32_kernel_name(name + "_pl_bnt") is None

    suffix = "t64x128x256_mw2_nw2_nb3_sk1_cm1_cn1"
    parse32 = dense.parse_mxfp8_32_wmma_kernel_name
    name = f"{dense.MX32_WMMA_NAME_PREFIX}_{suffix}"
    plain, piped = parse32(name), parse32(name + "_pl")
    assert (plain.pop("pipelined"), piped.pop("pipelined")) == (0, 1)
    assert plain == piped
    aspre = parse32(name + "_aspre_pl")
    assert aspre["pipelined"] == 1 and aspre["a_scale_preshuffled"]
    # Only the generic mxfp8_32 kernel has the pipelined loop.
    assert parse32(f"{dense.MX32_COMPUTE_WMMA_NAME_PREFIX}_{suffix}_pl") is None
    # _l2pf is compute-bound only, so it never combines with _pl: no regex
    # takes both suffixes, in either order.
    compute = f"{dense.MX32_COMPUTE_WMMA_NAME_PREFIX}_{suffix}"
    for tail in ("_l2pf", "_pl_l2pf", "_l2pf_pl", "_aspre_l2pf_pl"):
        assert parse32(f"{dense.MX32_WMMA_NAME_PREFIX}_{suffix}{tail}") is None, tail
    for tail in ("_l2pf_pl", "_pl_l2pf", "_l2pf_aspre_pl"):
        assert parse32(compute + tail) is None, tail
    pf = parse32(compute + "_l2pf")
    assert pf["l2_prefetch"] and pf["pipelined"] == 0
    bmm_name = bmm.bmm_mx32_kernel_name(192, 128, 256, 2, 2, 3)
    assert bmm.parse_bmm_mx32_kernel_name(bmm_name + "_l2pf") is None
    assert bmm.parse_bmm_mx32_kernel_name(bmm_name + "_l2pf_pl") is None
    name128 = f"{dense.WMMA_NAME_PREFIX}_{suffix}"
    assert dense.parse_wmma_kernel_name(name128 + "_pl") is None
    assert dense.parse_wmma_kernel_name(name128)["pipelined"] == 0


def test_mx32_name_without_pl_runs_single_fence_loop():
    from aiter.ops.flydsl import mxfp8_bpreshuffle_gemm_gfx1250 as dense

    def resolved(name, m):
        return dict(dense._resolved_wmma_config(name, m, True, True))["pipelined"]

    # tile_k >= 256, split_k 1, no cluster: the pipelined loop would apply,
    # but only ``_pl`` takes it, also after cluster_m is fitted to M.
    prefix = dense.MX32_WMMA_NAME_PREFIX
    for suffix, m in (
        ("t64x128x256_mw2_nw2_nb3_sk1_cm1_cn1", 64),
        ("t192x128x256_mw2_nw2_nb3_sk1_cm1_cn1", 192),
        ("t64x128x256_mw2_nw2_nb3_sk1_cm2_cn1", 64),
    ):
        assert resolved(f"{prefix}_{suffix}", m) == 0, suffix
        assert resolved(f"{prefix}_{suffix}_pl", m) == 1, suffix
    # No suffix other than ``_pl`` names a K loop.
    bname = bmm.bmm_mx32_kernel_name(192, 128, 256, 2, 2, 3)
    for tail in ("_nopl", "_pl0", "_PL"):
        assert bmm.parse_bmm_mx32_kernel_name(bname + tail) is None
        assert (
            dense.parse_mxfp8_32_wmma_kernel_name(
                f"{prefix}_t64x128x256_mw2_nw2_nb3_sk1_cm1_cn1{tail}"
            )
            is None
        )


def test_mx32_shipped_rows_take_the_k_loop_their_name_asks():
    """Every mxfp8_32 kernelName in the shipped tuned tables runs the
    pipelined K loop exactly when it ends in ``_pl``."""
    import csv
    import pathlib

    from aiter.ops.flydsl import mxfp8_bpreshuffle_gemm_gfx1250 as dense

    root = pathlib.Path(dense.__file__).resolve().parents[2] / "configs"
    names = set()
    for path in root.rglob("*.csv"):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if row.get("kernelName"):
                    names.add(row["kernelName"])
    parsed = {}
    for name in names:
        cfg = bmm.parse_bmm_mx32_kernel_name(name)
        if cfg is None:
            cfg = dense.parse_mxfp8_32_wmma_kernel_name(name)
        if cfg is not None:
            parsed[name] = cfg["pipelined"]
    assert any(not n.endswith("_pl") for n in parsed)
    wrong = sorted(n for n, p in parsed.items() if p != int(n.endswith("_pl")))
    assert not wrong, wrong[:5]


_PIPE_OK = {
    "mx32": True,
    "preload": False,
    "use_cluster": False,
    "split_k": 1,
    "tile_k": 256,
}


def test_pipelined_k_loop_check():
    from aiter.ops.flydsl.kernels.gemm_a8w8_gfx1250 import check_pipelined_k_loop

    assert check_pipelined_k_loop(1, **_PIPE_OK) is True
    assert check_pipelined_k_loop(0, **_PIPE_OK) is False
    # 0 never asks anything of the config.
    assert check_pipelined_k_loop(0, **{**_PIPE_OK, "tile_k": 128}) is False
    with pytest.raises(ValueError, match="tile_k >= 256"):
        check_pipelined_k_loop(1, **{**_PIPE_OK, "tile_k": 128})
    for key, value in (
        ("mx32", False),
        ("preload", True),
        ("use_cluster", True),
        ("split_k", 2),
        ("k_pipe", 2),
        ("b_nt", True),
        ("fuse_act_mul", True),
        ("gate_up", True),
        ("c_cache_modifier", 1),
        ("inline_task", True),
    ):
        with pytest.raises(ValueError, match="pipelined K loop needs"):
            check_pipelined_k_loop(1, **{**_PIPE_OK, key: value})
    for bad in (-1, 2):
        with pytest.raises(ValueError, match="must be 0 or 1"):
            check_pipelined_k_loop(bad, **_PIPE_OK)


def _launcher_params():
    import inspect

    from aiter.ops.flydsl.kernels.gemm_a8w8_gfx1250 import launch_gemm_a8w8

    return list(inspect.signature(launch_gemm_a8w8.func).parameters)


def test_launcher_forwards_every_parameter_to_the_builder():
    """launch_gemm_a8w8 is a thin wrapper over build_gemm_a8w8_task: a launcher
    parameter the builder also takes (``pipelined`` among them) must be passed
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
    assert "pipelined" in shared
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
        seen.append(args)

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


@pytest.mark.parametrize("pl", [False, True])
def test_bmm_mx32_launch_binds_pipelined(captured_launch, pl):
    b, m, n, k = 1, 64, 256, 1024
    name = bmm.bmm_mx32_kernel_name(64, 128, 256, 2, 2, 3) + ("_pl" if pl else "")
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
    bound = _bound(captured_launch[-1])
    assert bound["pipelined"] == int(pl)  # passed, not left to the default
    assert bound["fuse_act_mul"] is False and bound["act_limit"] == 0.0
    assert bound["gate_up"] is False and bound["swiglu_limit"] == 0.0
    assert bound["swiglu_oai"] is False
    assert (bound["k_pipe"], bound["b_nt"]) == (0, False)
    assert (bound["tile_m"], bound["tile_n"], bound["tile_k"]) == (64, 128, 256)


def test_gate_up_launch_binds_fuse_act_mul(captured_launch):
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
        name,
    )
    bound = _bound(captured_launch[-1])
    assert bound["fuse_act_mul"] is True and bound["act_limit"] == 10.0
    assert bound["fuse_quant_out"] is True
    # The interleaved gate/up epilogue of the shared experts is a different
    # mode: this launch leaves it off.
    assert bound["gate_up"] is False and bound["swiglu_limit"] == 0.0
    assert bound["swiglu_oai"] is False
    assert "pipelined" not in bound  # the loop does not apply: left at 0


@pytest.mark.parametrize("pl", [False, True])
def test_mxfp8_32_launch_binds_pipelined(monkeypatch, pl):
    """The generic 2-D mxfp8_32 runner passes ``pipelined`` after the trailing
    epilogue arguments of the launcher."""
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
        kernel_name=name + ("_pl" if pl else ""),
        num_buffers=3,
        scale_block=32,
        w_scale_32x32=True,
        pipelined=int(pl),
    )
    bound = _bound(seen[-1])
    assert bound["pipelined"] == int(pl)  # passed, not left to the default
    assert bound["is_mxscale"] is True and bound["block_size"] == 32
    assert bound["fuse_quant_out"] is False and bound["batched"] is False
    assert (bound["k_pipe"], bound["b_nt"]) == (0, False)
    assert bound["gate_up"] is False and bound["swiglu_limit"] == 0.0
    assert bound["swiglu_oai"] is False
    assert bound["fuse_act_mul"] is False and bound["act_limit"] == 0.0
    assert (bound["tile_m"], bound["tile_n"], bound["tile_k"]) == (64, 128, 256)


def test_shared_expert_gate_up_launch_binds_gate_up(monkeypatch):
    """SharedExperts._gate_up launches the A8W8 kernel with the interleaved
    gate/up epilogue; its positional arguments end at ``swiglu_oai``, so the
    ``pipelined`` parameter after them stays at its default."""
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
    assert "fuse_act_mul" not in bound and "pipelined" not in bound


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


@pytest.mark.parametrize(
    "version_str, parsed, expected",
    [
        ("0.5.3", (0, 5, 3), False),
        ("0.5.4", (0, 5, 4), False),
        ("0.5.5", (0, 5, 5), True),
        ("0.6.0", (0, 6, 0), True),
        ("0.6.1.dev1148", (0, 6, 1), True),
        ("1.0.0rc1", (1, 0, 0), True),
        ("", None, False),
        (None, None, False),
        ("dev", None, False),
    ],
)
def test_flydsl_sched_vgpr_version_gate(version_str, parsed, expected):
    from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import (
        MIN_SCHED_VGPR_FLYDSL,
        flydsl_version_at_least,
        parse_flydsl_version,
    )

    assert parse_flydsl_version(version_str) == parsed
    assert (
        flydsl_version_at_least(MIN_SCHED_VGPR_FLYDSL, version_str=version_str)
        is expected
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(pytest.main([__file__, "-v"]))
