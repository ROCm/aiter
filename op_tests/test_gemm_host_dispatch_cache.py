# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host-side dispatch caches of the GEMM wrappers must not change any answer.

* the batched mxfp8_32 heuristic memoised per M class picks exactly what the
  per-M heuristic picks;
* the mxscale bpreshuffle lookup's N/K pre-check answers like the padded-M walk
  and reports an untuned weight shape once;
* an 8-wave mxscale row is not run past its 32-bit bound (bmm's heuristic
  runs instead);
* the nested call (gemm_a8w8_blockscale -> gemm_a8w8_blockscale_bpreshuffle)
  reaches the native body rather than the public spelling, which now routes
  when no output buffer is named, and a rebound module attribute still wins.
  The public spelling stays registered under its own name, so
  `torch.ops.aiter.gemm_a8w8_blockscale_bpreshuffle` and `_eager_body` are
  still there for callers that use them.

The first two and the routing contract run on CPU; the numerical checks run
on any GPU whose arch has the kernel and skip elsewhere.
"""

import csv
import itertools
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from aiter import dtypes
from aiter.ops import gemm_exact_config, gemm_op_a8w8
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


def test_mx32_parse_cache_returns_private_copies():
    name = bmm.bmm_mx32_kernel_name(64, 128, 256, 2, 2, 3)
    first = bmm.parse_bmm_mx32_kernel_name(name)
    first["tile_m"] = -1
    assert bmm.parse_bmm_mx32_kernel_name(name)["tile_m"] == 64
    assert bmm.parse_bmm_mx32_kernel_name("not_a_kernel") is None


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
def test_mxscale_compute_row_serves_underfilled_m_tile(mxscale_table, tile_m, offset):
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
    # Below the tile, one full tile and a partial second tile all keep the row.
    m = tile_m + offset
    assert gemm_op_a8w8.get_mxscale_bpreshuffle_config(m, 7168, 8192, "128x128") is row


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


@pytest.mark.parametrize(
    "m,n,k,runs",
    [
        (8192, 9856, 6144, "mxfp8"),
        (108942, 9856, 6144, "mxfp8"),  # the last M the 8-wave kernel takes
        (108943, 9856, 6144, "bmm"),  # M * N * 2 >= 2**31
        (174763, 6144, 12288, "bmm"),
    ],
)
def test_mxscale_8wave_row_past_its_32bit_bound_runs_bmm(monkeypatch, m, n, k, runs):
    """The padded lookup sends every M above 8192 to an M = 8192 row: an 8-wave
    row there must not take an M its 32-bit buffers cannot index, which runs
    bmm's heuristic, as an untuned shape (main's kernel for these shapes)."""
    from aiter.ops.flydsl import batched_gemm_a8w8, mxscale_preshuffle_kernels

    name = "flydsl_mxfp8_8w_256x256x128_F8_F8_B16_1x4"
    row = {"libtype": "flydsl", "kernelId": "mxfp8", "kernelName": name}
    monkeypatch.setattr(gemm_op_a8w8, "get_mxscale_bpreshuffle_config", lambda *a: row)
    calls = []
    monkeypatch.setattr(
        mxscale_preshuffle_kernels,
        "run_gemm_a8w8_mxfp8_gfx950",
        lambda *a: calls.append(("mxfp8", a[5])),
    )
    monkeypatch.setattr(
        batched_gemm_a8w8,
        "run_bmm_a8w8_mxfp8",
        lambda *a, **kw: calls.append(("bmm", kw["kernel_name"])),
    )
    meta = {"device": "meta"}
    gemm_op_a8w8._gemm_mxscale_bpreshuffle(
        torch.empty(m, k, dtype=dtypes.fp8, **meta),
        torch.empty(n, k, dtype=dtypes.fp8, **meta),
        torch.empty(m, k // 32, dtype=dtypes.fp8_e8m0, **meta),
        torch.empty(n, k // 32, dtype=dtypes.fp8_e8m0, **meta),
        torch.empty(m, n, dtype=dtypes.bf16, **meta),
    )
    assert calls == [("mxfp8", name) if runs == "mxfp8" else ("bmm", None)]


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


class _ExactTensorMeta:
    def __init__(self, shape, dtype, *, contiguous=True):
        self.shape = tuple(shape)
        self.dtype = dtype
        self._contiguous = contiguous
        self.device = "cpu"

    def is_contiguous(self):
        return self._contiguous

    def contiguous(self):
        return self


def _exact_fp8_cases():
    path = Path(__file__).parent / "fixtures/kimik3_fp8_exact_dispatch.json"
    with path.open(encoding="utf-8") as stream:
        fixture = json.load(stream)
    assert fixture["source_commit"] == "c99781c9c1314b3363ee39e5f253a084728b486d"
    return fixture["cases"]


def _exact_fp8_operands(case, m=None):
    m = case["M"] if m is None else m
    n, k = case["N"], case["K"]
    x = _ExactTensorMeta((m, k), "torch.float8_e4m3fn")
    w = _ExactTensorMeta((n, k), "torch.float8_e4m3fn")
    out = _ExactTensorMeta((m, n), "torch.bfloat16")
    if case["scheme"] == "e8m0":
        xs = _ExactTensorMeta((m, k // 128), "torch.float8_e8m0fnu")
        ws = _ExactTensorMeta((n // 128, k // 128), "torch.float8_e8m0fnu")
    else:
        xs = _ExactTensorMeta((m, 1), "torch.float32")
        ws = _ExactTensorMeta((n, 1), "torch.float32")
    return [x, w, xs, ws, out]


def _exact_fp8_lookup(case, operands=None, *, m=None, gfx="gfx1250", cu_num=256):
    if operands is None:
        operands = _exact_fp8_operands(case, m)
    return gemm_exact_config.get_kimik3_fp8_exact_config(
        case["scheme"], *operands, gfx=gfx, cu_num=cu_num
    )


@pytest.fixture
def exact_fp8_cases(monkeypatch):
    for name in (
        "AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE",
        "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE",
        "AITER_SELECT",
    ):
        monkeypatch.delenv(name, raising=False)
    gemm_exact_config._load_exact_configs.cache_clear()
    yield _exact_fp8_cases()
    gemm_exact_config._load_exact_configs.cache_clear()


def test_kimik3_exact_fp8_accepted_recommendations(exact_fp8_cases):
    assert len(exact_fp8_cases) == 675
    counts = {"retuned": 0, "c997_default": 0, None: 0}
    compatibility = set()
    recommended = {"exact": 0, "default": 0}
    for case in exact_fp8_cases:
        selected = _exact_fp8_lookup(case)
        got = None if selected is None else selected["kernelName"]
        assert got == case["expected_exact_kernel"], (case["shape"], case["M"])
        provenance = case["expected_override_provenance"]
        counts[provenance] += 1
        recommended[case["selection"]] += 1
        if provenance == "c997_default":
            assert case["selection"] == "default"
            assert got == case["expected_default_requested_kernel"]
            assert case["expected_effective_kernel"] == case["expected_default_kernel"]
            compatibility.add((case["shape"], case["M"]))
        if selected is not None:
            assert selected["libtype"] == "flydsl"
            # A caller cannot corrupt the cached row through its private copy.
            selected["kernelName"] = "corrupted"
            assert _exact_fp8_lookup(case)["kernelName"] == got
    assert counts == {"retuned": 162, "c997_default": 3, None: 510}
    assert recommended == {"exact": 162, "default": 513}
    assert compatibility == {("mla_q_b", 256), ("ffn_down", 120), ("ffn_down", 128)}
    m48 = next(c for c in exact_fp8_cases if c["shape"] == "mla_qkv_a" and c["M"] == 48)
    assert m48["selection"] == "default" and _exact_fp8_lookup(m48) is None


def test_kimik3_exact_fp8_unmeasured_neighbors_miss(exact_fp8_cases):
    measured = {(c["scheme"], c["M"], c["N"], c["K"]) for c in exact_fp8_cases}
    for case in exact_fp8_cases:
        if case["expected_exact_kernel"] is None:
            continue
        for m in (case["M"] - 1, case["M"] + 1):
            if (case["scheme"], m, case["N"], case["K"]) not in measured:
                assert _exact_fp8_lookup(case, m=m) is None, (case["shape"], m)


@pytest.mark.parametrize("scheme", ["e8m0", "ptpc"])
def test_kimik3_exact_fp8_contract_guards(exact_fp8_cases, scheme):
    case = next(
        c
        for c in exact_fp8_cases
        if c["scheme"] == scheme and c["selection"] == "exact"
    )
    assert _exact_fp8_lookup(case) is not None
    for gfx, cu in (
        ("gfx950", 256),
        ("gfx1250a0", 256),
        ("gfx1250", 255),
        ("gfx942", 304),
    ):
        assert _exact_fp8_lookup(case, gfx=gfx, cu_num=cu) is None
    for index, dtype in (
        (0, "torch.int8"),
        (1, "torch.float8_e4m3fnuz"),
        (4, "torch.float16"),
        (2, "torch.float16"),
        (3, "torch.float16"),
    ):
        args = _exact_fp8_operands(case)
        args[index].dtype = dtype
        assert _exact_fp8_lookup(case, args) is None
    for index in range(5):
        args = _exact_fp8_operands(case)
        args[index]._contiguous = False
        assert _exact_fp8_lookup(case, args) is None
    for index, shape in (
        (0, (1, case["M"], case["K"])),
        (1, (case["N"], case["K"] + 128)),
        (2, (1, case["M"])),
        (3, (1, case["N"])),
        (4, (case["M"], case["N"] + 1)),
    ):
        args = _exact_fp8_operands(case)
        args[index].shape = shape
        assert _exact_fp8_lookup(case, args) is None
    # Shape-identical metadata in the other quantization mode must miss.
    other = dict(case, scheme="ptpc" if scheme == "e8m0" else "e8m0")
    assert _exact_fp8_lookup(other, _exact_fp8_operands(case)) is None


@pytest.mark.parametrize("scheme", ["e8m0", "ptpc"])
def test_kimik3_exact_fp8_explicit_selection_wins(exact_fp8_cases, monkeypatch, scheme):
    case = next(
        c
        for c in exact_fp8_cases
        if c["scheme"] == scheme and c["selection"] == "exact"
    )
    env_name = (
        "AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE"
        if scheme == "e8m0"
        else "AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE"
    )
    monkeypatch.setenv(env_name, "caller_selected.csv")
    assert _exact_fp8_lookup(case) is None
    monkeypatch.delenv(env_name)
    assert _exact_fp8_lookup(case) is not None
    monkeypatch.setenv("AITER_SELECT", " POWER ")
    assert _exact_fp8_lookup(case) is None
    monkeypatch.setenv("AITER_SELECT", "latency")
    assert _exact_fp8_lookup(case) is not None


def test_kimik3_exact_fp8_csv_injection_and_duplicate(
    exact_fp8_cases, monkeypatch, tmp_path
):
    path = tmp_path / "injected.csv"
    row = {
        "scheme": "ptpc",
        "gfx": "gfx1250",
        "cu_num": 256,
        "M": 7,
        "N": 24576,
        "K": 512,
        "libtype": "flydsl",
        "splitK": 1,
        "kernelName": "injected_kernel",
        "provenance": "retuned",
    }

    def write_rows(rows):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        gemm_exact_config._load_exact_configs.cache_clear()

    monkeypatch.setattr(gemm_exact_config, "_TABLE", path)
    case = dict(scheme="ptpc", M=7, N=24576, K=512)
    write_rows([row])
    assert _exact_fp8_lookup(case)["kernelName"] == "injected_kernel"
    assert _exact_fp8_lookup(case, m=6) is None
    write_rows([])
    assert _exact_fp8_lookup(case) is None
    write_rows([row, row])
    with pytest.raises(ValueError, match="Duplicate exact FP8 configuration"):
        _exact_fp8_lookup(case)


@pytest.fixture
def exact_native_dispatch(monkeypatch):
    # Model the GPU operand metadata on CPU; no backend is compiled or launched.
    kinds = SimpleNamespace(
        bf16="torch.bfloat16",
        fp16="torch.float16",
        fp8="torch.float8_e4m3fn",
        fp8_e8m0="torch.float8_e8m0fnu",
        fp32="torch.float32",
        i8="torch.int8",
    )
    monkeypatch.setattr(gemm_op_a8w8, "dtypes", kinds)
    monkeypatch.setattr(gemm_op_a8w8, "get_gfx", lambda: "gfx1250")
    monkeypatch.setattr(gemm_op_a8w8, "get_cu_num", lambda: 256)
    calls = {"lookup": [], "launch": []}
    default = {"libtype": "flydsl", "splitK": 1, "kernelName": "existing_default"}

    def lookup(*args):
        calls["lookup"].append(args)
        return default

    def launch(x, w, xs, ws, y, config):
        calls["launch"].append((x, w, xs, ws, y, config))
        return y

    monkeypatch.setattr(gemm_op_a8w8, "get_GEMM_config_with_quant_type", lookup)
    monkeypatch.setattr(gemm_op_a8w8, "get_mxscale_bpreshuffle_config", lookup)
    monkeypatch.setattr(gemm_op_a8w8, "gemm_a8w8_bpreshuffle_flydsl", launch)
    monkeypatch.setattr(gemm_op_a8w8, "gemm_a8w8_mxfp8_128_bpreshuffle_flydsl", launch)

    def run(case, operands=None):
        args = _exact_fp8_operands(case) if operands is None else operands
        calls["lookup"].clear()
        calls["launch"].clear()
        if case["scheme"] == "ptpc":
            result = gemm_op_a8w8._gemm_a8w8_bpreshuffle_into(*args)
        else:
            result = gemm_op_a8w8._gemm_a8w8_blockscale_bpreshuffle_native(
                *args[:4], dtype=args[4].dtype, out=args[4]
            )
        assert result is args[4]
        return calls

    return run


def test_kimik3_exact_fp8_native_entry_selection(
    exact_fp8_cases, exact_native_dispatch
):
    for case in exact_fp8_cases:
        calls = exact_native_dispatch(case)
        assert len(calls["launch"]) == 1
        config = calls["launch"][0][-1]
        if case["expected_exact_kernel"] is None:
            assert len(calls["lookup"]) == 1
            assert config["kernelName"] == "existing_default"
        else:
            assert calls["lookup"] == []
            assert config["kernelName"] == case["expected_exact_kernel"]


@pytest.mark.parametrize("scheme", ["e8m0", "ptpc"])
def test_kimik3_exact_fp8_native_precedence(
    exact_fp8_cases, exact_native_dispatch, monkeypatch, scheme
):
    case = next(
        c
        for c in exact_fp8_cases
        if c["scheme"] == scheme and c["selection"] == "exact"
    )
    env = gemm_exact_config._CONFIG_ENV[scheme]
    for name, value in ((env, "custom.csv"), ("AITER_SELECT", "power")):
        monkeypatch.setenv(name, value)
        calls = exact_native_dispatch(case)
        assert len(calls["lookup"]) == 1
        assert calls["launch"][0][-1]["kernelName"] == "existing_default"
        monkeypatch.delenv(name)
    # A neighboring unmeasured M must still enter the original selector.
    neighbor = dict(case, M=case["M"] + 1)
    assert _exact_fp8_lookup(neighbor) is None
    calls = exact_native_dispatch(neighbor)
    assert len(calls["lookup"]) == 1
    assert calls["launch"][0][-1]["kernelName"] == "existing_default"


def test_kimik3_exact_fp8_ptpc_padding_and_int8_preserved(
    exact_fp8_cases, exact_native_dispatch, monkeypatch
):
    case = next(
        c
        for c in exact_fp8_cases
        if c["scheme"] == "ptpc" and c["selection"] == "exact"
    )
    args = _exact_fp8_operands(case)
    padded_k = case["K"] + 128
    args[1].shape = (case["N"], padded_k)
    lookups = []

    def lookup(m, n, k, *rest):
        lookups.append(k)
        if k == padded_k:
            return {"libtype": "flydsl", "splitK": 1, "kernelName": "padded_default"}
        return None

    padding = []

    def pad(x, extent, value):
        padding.append((extent, value))
        return _ExactTensorMeta((case["M"], padded_k), x.dtype)

    monkeypatch.setattr(gemm_op_a8w8, "get_GEMM_config_with_quant_type", lookup)
    monkeypatch.setattr(gemm_op_a8w8.F, "pad", pad)
    calls = exact_native_dispatch(case, args)
    assert lookups == [case["K"], padded_k]
    assert padding == [((0, 128), 0)]
    assert calls["launch"][0][0].shape == (case["M"], padded_k)
    assert calls["launch"][0][-1]["kernelName"] == "padded_default"

    # INT8 must not ask the FP8 helper and must look up physical K directly.
    lookups.clear()
    args[0].dtype = args[1].dtype = "torch.int8"
    monkeypatch.setattr(gemm_op_a8w8, "_int8_row_runs_on_flydsl", lambda *a: True)
    monkeypatch.setattr(
        gemm_op_a8w8,
        "get_kimik3_fp8_exact_config",
        lambda *a, **kw: pytest.fail("INT8 entered the FP8 exact lookup"),
    )
    exact_native_dispatch(case, args)
    assert lookups == [padded_k]


def test_kimik3_exact_fp8_group32_preserved(
    exact_fp8_cases, exact_native_dispatch, monkeypatch
):
    case = next(
        c
        for c in exact_fp8_cases
        if c["scheme"] == "e8m0" and c["selection"] == "exact"
    )
    args = _exact_fp8_operands(case)
    args[2].shape = (case["M"], case["K"] // 32)
    args[3].shape = (case["N"] // 32, case["K"] // 32)
    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.flydsl.batched_gemm_a8w8",
        SimpleNamespace(bmm_a8w8_mxfp8_supported=lambda block: True),
    )
    seen = []

    def group32(*operands):
        seen.append(operands)
        return operands[-1]

    monkeypatch.setattr(gemm_op_a8w8, "_gemm_mxscale_bpreshuffle", group32)
    monkeypatch.setattr(
        gemm_op_a8w8,
        "get_kimik3_fp8_exact_config",
        lambda *a, **kw: pytest.fail("group32 entered the 1x128 exact lookup"),
    )
    calls = exact_native_dispatch(case, args)
    assert seen == [tuple(args)]
    assert calls == {"lookup": [], "launch": []}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(pytest.main([__file__, "-v"]))
