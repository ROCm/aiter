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

* the a4w4 FlyDSL adapter's record of a served call (_A4W4Launch) answers
  like the checked path in every state it can be in, and the mxpsh name
  grammar, validity rules and catalog ids of the _nt / _la kernels it serves
  hold.

The first two, the routing contract and the name / validity / id checks run on
CPU; the numerical checks run on any GPU whose arch has the kernel and skip
elsewhere.
"""

import itertools
import logging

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


# --- a4w4 MXFP4 FlyDSL mxpsh kernels: names, validity, ids (CPU) -------------

_MX4 = "flydsl_mxpsh_{}_F4_F4_B16_{}_sk{}{}"
_MFMA_1X32 = {
    "a_scale_block": "1x32",
    "b_scale_block": "1x32",
    "a_scale_layout": "mfma_tile",
    "b_scale_layout": "mfma_tile",
}


def _mxpsh():
    from aiter.ops.flydsl.gemm_tune import flydsl_gemm_mxscale_preshuffle_common

    return flydsl_gemm_mxscale_preshuffle_common


@pytest.mark.parametrize("suffix", ["", "_nt", "_la", "_nt_la"])
@pytest.mark.parametrize("tile", ["32x128x256", "64x512x256", "256x256x256"])
def test_mxpsh_fp4_name_round_trip(tile, suffix):
    mx = _mxpsh()
    name = _MX4.format(tile, "w0_x4", 1, suffix)
    params = mx.parse_kernel_name(name)
    assert params is not None
    assert (params["b_nt"], params["b_ahead"]) == ("_nt" in suffix, "_la" in suffix)
    assert not params["prefetch"] and not params["fused_split_k"]
    ki = mx.kernelInstance(**params)
    assert ki.name == name and mx.instance_valid(ki)
    # Every such kernel has one catalog id, in the range of its variant.
    ids = [i for i, k in mx.kernels_list.items() if k == ki]
    assert len(ids) == 1
    base = {
        "": 0,
        "_nt": mx.KERNEL_ID_BASE_NT,
        "_la": mx.KERNEL_ID_BASE_LA,
        "_nt_la": mx.KERNEL_ID_BASE_NT_LA,
    }[suffix]
    assert base <= ids[0] < base + 1_000_000


@pytest.mark.parametrize(
    "name",
    [
        _MX4.format("32x128x256", "w0_x4", 1, "_la_nt"),  # _nt comes before _la
        _MX4.format("32x128x256", "w0_x4", 1, "_nt_nt"),
        _MX4.format("32x128x256", "w0_x4", 1, "_la2"),
    ],
)
def test_mxpsh_name_rejects_unknown_suffix(name):
    assert _mxpsh().parse_kernel_name(name) is None


@pytest.mark.parametrize(
    "name",
    [
        _MX4.format("32x128x256", "w0_x4", 2, "_nt"),  # split-K
        _MX4.format("32x128x256", "w0_x4", 2, "_la"),
        _MX4.format("64x128x128", "w0_x4", 1, "_la"),  # a scale word is 256 K
        "flydsl_mxpsh_32x128x256_F8_F8_B16_w0_x4_sk1_nt",  # fp8: _pf_nt only
        "flydsl_mxpsh_32x128x256_F8_F8_B16_w0_x4_sk1_la",
    ],
)
def test_mxpsh_nt_la_instance_rules(name):
    mx = _mxpsh()
    params = mx.parse_kernel_name(name)
    assert params is not None
    assert not mx.instance_valid(mx.kernelInstance(**params))


def test_mxpsh_nt_la_fits_shape_rules():
    mx = _mxpsh()

    def fits(suffix, m, n, k, tile="32x128x256", **scales):
        ki = mx.kernelInstance(
            **mx.parse_kernel_name(_MX4.format(tile, "w0_x4", 1, suffix))
        )
        return mx.fits_shape(ki, m, n, k, **{**_MFMA_1X32, **scales})

    for suffix in ("_nt", "_la", "_nt_la"):
        assert fits(suffix, 32, 53248, 16384)
        # Pre-shuffled 1x32 scales only.
        assert not fits(
            suffix, 32, 53248, 16384, a_scale_layout="row", b_scale_layout="row"
        )
        # Whole N and K tiles, as the plain kernel.
        assert not fits(suffix, 32, 53248 + 64, 16384)
        assert not fits(suffix, 32, 53248, 16384 + 128)
    assert not fits(
        "_la", 32, 53248, 16384, b_scale_block="32x32", b_scale_layout="row"
    )
    # _nt: B is read once, by a single M tile; _la takes any M.
    assert fits("_nt", 1, 53248, 16384) and not fits("_nt", 33, 53248, 16384)
    assert not fits("_nt_la", 33, 53248, 16384) and fits("_la", 33, 53248, 16384)
    assert fits("_nt", 64, 53248, 16384, tile="64x128x256")
    # No byte floor: whether a small B is worth streaming is the tuned row's
    # measurement, so the name of a tuned row is never refused by size.
    assert fits("_nt", 32, 512, 256) and fits("_nt_la", 32, 512, 256)


def _a4w4_tuner(monkeypatch):
    """The a4w4 tuner script as a module (its import reseeds torch's RNG)."""
    import importlib
    import pathlib

    csrc = pathlib.Path(__file__).resolve().parents[1] / "csrc"
    monkeypatch.syspath_prepend(str(csrc / "ck_gemm_a4w4_blockscale"))
    rng = torch.random.get_rng_state()
    try:
        return importlib.import_module("gemm_a4w4_blockscale_tune")
    finally:
        torch.random.set_rng_state(rng)


@pytest.mark.parametrize(
    "m, n, k",
    [(1, 5120, 768), (32, 1024, 5120), (128, 5120, 768), (16, 53248, 16384)],
)
def test_a4w4_tuner_sweeps_nt_only_on_request(monkeypatch, m, n, k):
    # fits_shape refuses no _nt name by B size, so the tuner's sweep is where
    # the non-temporal kernels are cut: off unless asked for, at any B size.
    tune = _a4w4_tuner(monkeypatch)
    mx = _mxpsh()

    def sweep(**kwargs):
        names = tune.preshuffle_candidates(m, n, k, {"flydsl"}, False, **kwargs)
        assert len(names) == len(set(names))
        return [mx.kernelInstance(**mx.parse_kernel_name(name)) for name in names]

    default, streamed = sweep(), sweep(stream_b=True)
    assert default and not any(ki.b_nt for ki in default)
    assert all(ki.split_k == 1 for ki in streamed)
    plain = [ki.name for ki in streamed if not ki.b_nt]
    assert plain == [ki.name for ki in default]
    # Every _nt / _nt_la candidate is the non-temporal twin of a default one
    # with M inside its single M tile: the option at most doubles the sweep.
    nt = [ki for ki in streamed if ki.b_nt]
    assert nt and all(ki.tile_m >= m for ki in nt)
    twins = {ki.name.replace("_nt", "") for ki in nt}
    assert len(twins) == len(nt) and twins <= set(plain)
    assert twins == {ki.name for ki in default if ki.tile_m >= m}


def test_a4w4_tuner_stream_b_option_defaults_off(monkeypatch):
    tune = _a4w4_tuner(monkeypatch)
    tuner = tune.GemmA4W4BlockScaleTuner("t", description="t")
    assert tuner.parser.get_default("flydsl_stream_b") is False
    assert tuner.parser.get_default("backends") == "ck,asm"


def test_mxpsh_catalog_ids_are_append_only():
    from dataclasses import replace

    mx = _mxpsh()
    kl = mx.kernels_list
    # Ids a tuned CSV may hold keep their kernels: first, middle and last of
    # the plain range as they were before the _nt / _la ranges were appended.
    assert kl[0].name == "flydsl_mxpsh_32x16x256_F4_F4_B16_w0_x0_sk1"
    assert kl[5000].name == "flydsl_mxpsh_128x32x256_F4_F4_B16_w4_x0_sk9"
    assert kl[39167].name == "flydsl_mxpsh_192x192x256_F8_F8_B16_w2_x4_sk32"
    assert len({ki.name for ki in kl.values()}) == len(kl)
    bases = {
        (True, False): mx.KERNEL_ID_BASE_NT,
        (False, True): mx.KERNEL_ID_BASE_LA,
        (True, True): mx.KERNEL_ID_BASE_NT_LA,
    }
    assert sorted(bases.values()) == [9_000_000, 10_000_000, 11_000_000]
    seen = dict.fromkeys(bases, 0)
    for i, ki in kl.items():
        variant = (ki.b_nt and not ki.prefetch, ki.b_ahead)
        if variant == (False, False):
            # Nothing else lives in the new ranges.
            assert not 9_000_000 <= i < 12_000_000, (i, ki.name)
            continue
        base = bases[variant]
        # Each is the plain kernel of its tile, at that kernel's id + base.
        assert kl[i - base] == replace(ki, b_nt=False, b_ahead=False), (i, ki.name)
        seen[variant] += 1
    assert all(seen.values()), seen
    # The other mxfp8 kernel families of the table stay clear of the ranges.
    # (the mxfp8 tuner's xcd-reordered candidates sit at 7M, the K-wave range at 8M).
    assert mx.KERNEL_ID_BASE_8WAVE < mx.KERNEL_ID_BASE_4WAVE < 7_000_000
    assert max(mx.kernels_list_4wave, default=0) < 7_000_000
    assert mx.KERNEL_ID_BASE_KWAVE == 8_000_000
    assert max(mx.kernels_list_kwave, default=0) < 9_000_000
    assert max(kl) < 12_000_000


@pytest.mark.parametrize("m,n,k", [(1, 53248, 16384), (64, 1024, 1024)])
def test_mxpsh_untuned_heuristic_keeps_plain_kernels(monkeypatch, m, n, k):
    from aiter.jit.utils import chip_info
    from aiter.ops.flydsl import mxscale_preshuffle_kernels as mk

    monkeypatch.setattr(chip_info, "get_cu_num", lambda: 256)
    mk._heuristic_tile.cache_clear()
    ki = mk._heuristic_tile("fp4", "fp4", m, n, k, tuple(sorted(_MFMA_1X32.items())))
    mk._heuristic_tile.cache_clear()
    assert ki is not None and not ki.b_nt and not ki.b_ahead


# --- a4w4 cached launch: helpers (CPU) ---------------------------------------


def test_env_membership_follows_os_environ(monkeypatch):
    import os

    from aiter.ops.flydsl.kernels import tensor_shim

    name = "AITER_TEST_ENV_MEMBERSHIP"
    monkeypatch.delenv(name, raising=False)
    mapping, key = tensor_shim.env_membership(name)
    assert key not in mapping
    monkeypatch.setenv(name, "1")
    assert key in mapping
    monkeypatch.delenv(name)
    assert key not in mapping
    os.environ[name] = ""
    try:
        assert key in mapping  # set and empty is still set
    finally:
        del os.environ[name]
    # An os.environ without CPython's dict: the mapping is os.environ itself.
    plain = {name: "1"}
    monkeypatch.setattr(tensor_shim.os, "environ", plain)
    assert tensor_shim.env_membership(name) == (plain, name)


def test_current_device_index_is_a_device_getter():
    from aiter.ops.flydsl.kernels import tensor_shim

    assert callable(tensor_shim.current_device_index)
    if _gpu():
        assert tensor_shim.current_device_index() == torch.cuda.current_device()


def test_recorded_function_reads_the_launchers_compiled_function(monkeypatch):
    """What recorded_function reads of a launcher with no AOT binding: the
    function compiled for the device, and none of it under COMPILE_ONLY."""
    from aiter.ops.flydsl import mxscale_preshuffle_kernels as mk

    class Launcher:
        def __init__(self):
            self._cf_by_specialization = {"dev": "compiled"}

    monkeypatch.delenv("COMPILE_ONLY", raising=False)
    assert mk.recorded_function(Launcher(), "dev") == ("compiled", None, None, None)
    assert mk.recorded_function(Launcher(), "other")[0] is None
    assert mk.recorded_function(object(), "dev")[0] is None
    monkeypatch.setenv("COMPILE_ONLY", "1")
    assert mk.recorded_function(Launcher(), "dev")[0] is None


# --- a4w4 cached launch: the record's states (gfx950 GPU) --------------------

_A4_LA = "flydsl_mxpsh_32x128x256_F4_F4_B16_w0_x0_sk1_la"
_A4_N, _A4_K = 512, 1024


def _a4w4_gfx950():
    from aiter.jit.utils.chip_info import get_gfx_runtime
    from aiter.ops import gemm_op_a4w4

    return _gpu() and gemm_op_a4w4._FLYDSL_AVAILABLE and get_gfx_runtime() == "gfx950"


def _a4_operands(m, n=_A4_N, k=_A4_K, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def u8(lo, hi, *shape):
        return torch.randint(
            lo, hi, shape, dtype=torch.uint8, device="cuda", generator=gen
        )

    return (
        u8(0, 256, m, k // 2),
        u8(0, 256, n, k // 2),
        u8(120, 131, (m + 255) // 256 * 256, k // 32),
        u8(120, 131, (n + 255) // 256 * 256, k // 32),
    )


def _a4_run(a, b, sa, sb, name=_A4_LA, rows=None, fresh=False):
    """(result, out) of one adapter call into a NaN-filled output."""
    from aiter.ops import gemm_op_a4w4

    if fresh:
        gemm_op_a4w4._A4W4_FLYDSL_LAUNCHES.clear()
    m = a.numel() // a.shape[-1]
    out = torch.full(
        (rows or m, b.shape[0]), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    result = gemm_op_a4w4._gemm_a4w4_preshuffle(a, b, sa, sb, out, name)
    torch.cuda.synchronize()
    return result, out


def _a4_same(x, y):
    return (
        x is not None
        and y is not None
        and x.shape == y.shape
        and not torch.isnan(x.float()).any().item()
        and torch.equal(x.view(torch.int16), y.view(torch.int16))
    )


@pytest.fixture
def a4_record():
    """The record of one served call of _A4_LA, its operands and the launches
    that did not take the in-frame path."""
    if not _a4w4_gfx950():
        pytest.skip("needs a gfx950 GPU and FlyDSL")
    from aiter.ops import gemm_op_a4w4

    ops = _a4_operands(48)
    saved = dict(gemm_op_a4w4._A4W4_FLYDSL_LAUNCHES)
    result, _ = _a4_run(ops[0][:32].contiguous(), *ops[1:], fresh=True)
    assert result is not None
    (record,) = gemm_op_a4w4._A4W4_FLYDSL_LAUNCHES.values()
    wrapped = []
    launch = record.launch

    def counted(*args):
        wrapped.append(args[-2])
        return launch(*args)

    record.launch = counted
    yield record, ops, wrapped
    gemm_op_a4w4._A4W4_FLYDSL_LAUNCHES.clear()
    gemm_op_a4w4._A4W4_FLYDSL_LAUNCHES.update(saved)


def _a4_reference(*ops, **kwargs):
    """The checked path's answer, leaving the records as they were."""
    from aiter.ops import gemm_op_a4w4

    saved = dict(gemm_op_a4w4._A4W4_FLYDSL_LAUNCHES)
    try:
        return _a4_run(*ops, fresh=True, **kwargs)[0]
    finally:
        gemm_op_a4w4._A4W4_FLYDSL_LAUNCHES.clear()
        gemm_op_a4w4._A4W4_FLYDSL_LAUNCHES.update(saved)


def test_a4w4_record_launches_the_compiled_function_in_frame(a4_record):
    record, ops, wrapped = a4_record
    # Fails when the launcher's compiled function is no longer where
    # recorded_function looks for it (the launch would silently slow down).
    assert record.fast and record.state[0] is not None
    assert (record.max_m, record.n, record.k_half) == (None, _A4_N, _A4_K // 2)
    hit, _ = _a4_run(*ops)  # another M than the recorded call
    assert not wrapped
    assert _a4_same(hit, _a4_reference(*ops))


def test_a4w4_record_other_operand_layouts(a4_record):
    _, (a, b, sa, sb), wrapped = a4_record
    big = _a4_operands(80, seed=1)[0]
    view = big[5:45]  # storage offset
    assert _a4_same(_a4_run(view, b, sa, sb)[0], _a4_reference(view.clone(), b, sa, sb))
    a3 = a[:16].reshape(2, 8, -1).contiguous()  # leading dims
    hit, _ = _a4_run(a3, b, sa, sb)
    assert tuple(hit.shape) == (2, 8, _A4_N)
    flat = _a4_reference(a[:16].contiguous(), b, sa, sb)
    assert _a4_same(hit.reshape(16, _A4_N), flat)
    hit, out = _a4_run(a[:7].contiguous(), b, sa, sb, rows=256)  # padded out
    assert _a4_same(hit, _a4_reference(a[:7].contiguous(), b, sa, sb))
    assert torch.isnan(out[7:].float()).all().item()
    assert not wrapped


def test_a4w4_record_tensor_classes_take_the_wrapped_launch(a4_record):
    record, (a, b, sa, sb), wrapped = a4_record

    class Sub(torch.Tensor):
        pass

    ref = _a4_reference(a, b, sa, sb)
    param = torch.nn.Parameter(b, requires_grad=False)
    assert _a4_same(_a4_run(a, param, sa, sb)[0], ref) and not wrapped
    assert _a4_same(_a4_run(a.as_subclass(Sub), b, sa, sb)[0], ref)
    assert wrapped == [48]
    record.raw_stream = None  # a torch without the raw stream getter
    assert _a4_same(_a4_run(a, b, sa, sb)[0], ref)
    assert wrapped == [48, 48]


def test_a4w4_record_compile_only_launches_nothing(a4_record, monkeypatch):
    record, ops, wrapped = a4_record
    monkeypatch.setenv("COMPILE_ONLY", "1")
    _, out = _a4_run(*ops)
    assert torch.isnan(out.float()).all().item()
    assert record.state[0] is None and len(wrapped) == 1
    monkeypatch.delenv("COMPILE_ONLY")
    hit, _ = _a4_run(*ops)
    assert record.state[0] is not None and len(wrapped) == 1
    assert _a4_same(hit, _a4_reference(*ops))


def test_a4w4_record_follows_the_aot_cache_epoch(a4_record):
    record, ops, _ = a4_record
    aot = record.state[1]
    if not aot:
        pytest.skip("the launcher has no AOT binding in this mode")
    epoch = aot.cache.epoch
    aot.cache.invalidate()
    assert aot.cache.epoch != epoch
    hit, _ = _a4_run(*ops)
    assert record.state[2] == aot.cache.epoch
    assert _a4_same(hit, _a4_reference(*ops))


def test_a4w4_record_side_stream_and_graph_replay(a4_record):
    from aiter.ops import gemm_op_a4w4

    _, (a, b, sa, sb), _ = a4_record
    ref = _a4_reference(a, b, sa, sb)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        hit, _ = _a4_run(a, b, sa, sb)
    stream.synchronize()
    assert _a4_same(hit, ref)
    a2 = a.clone()
    out = torch.full((48, _A4_N), float("nan"), dtype=torch.bfloat16, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gemm_op_a4w4._gemm_a4w4_preshuffle(a2, b, sa, sb, out, _A4_LA)
    a2.copy_(_a4_operands(48, seed=2)[0])
    graph.replay()
    torch.cuda.synchronize()
    assert _a4_same(out, _a4_reference(a2, b, sa, sb))


def test_a4w4_record_refuses_what_the_checked_path_refuses(a4_record):
    _, (a, b, sa, sb), _ = a4_record
    cases = {
        "short A_scale": (a, b, sa[:32], sb),
        "short B_scale": (a, b, sa, sb[:256]),
        "two-byte A": (a.view(torch.int16), b, sa, sb),
        "strided A": (a[::2], b, sa, sb),
        "B with a third dim": (a, b.view(_A4_N, -1, 1), sa, sb),
        "no rows": (a[:0], b, sa, sb),
    }

    def answer(run, ops):
        try:
            result = run(*ops)
        except Exception as exc:  # noqa: BLE001
            return type(exc).__name__
        return None if result is None else tuple(result.shape)

    for what, ops in cases.items():
        hit = answer(lambda *o: _a4_run(*o)[0], ops)
        assert hit == answer(_a4_reference, ops), what


def test_a4w4_nt_record_stays_on_a_single_m_tile():
    if not _a4w4_gfx950():
        pytest.skip("needs a gfx950 GPU and FlyDSL")
    from aiter.ops import gemm_op_a4w4

    name = "flydsl_mxpsh_32x128x256_F4_F4_B16_w0_x0_sk1_nt"
    a, b, sa, sb = _a4_operands(64)
    saved = dict(gemm_op_a4w4._A4W4_FLYDSL_LAUNCHES)
    try:
        first, _ = _a4_run(a[:16].contiguous(), b, sa, sb, name, fresh=True)
        assert first is not None
        (record,) = gemm_op_a4w4._A4W4_FLYDSL_LAUNCHES.values()
        assert record.max_m == 32
        # Two M tiles would read B twice: the kernel does not fit, hit or miss.
        result, out = _a4_run(a, b, sa, sb, name)
        assert result is None and torch.isnan(out.float()).all().item()
        hit, _ = _a4_run(a[:32].contiguous(), b, sa, sb, name)
        miss, _ = _a4_run(a[:32].contiguous(), b, sa, sb, name, fresh=True)
        plain, _ = _a4_run(
            a[:32].contiguous(), b, sa, sb, name.removesuffix("_nt"), fresh=True
        )
        assert _a4_same(hit, miss) and _a4_same(hit, plain)
    finally:
        gemm_op_a4w4._A4W4_FLYDSL_LAUNCHES.clear()
        gemm_op_a4w4._A4W4_FLYDSL_LAUNCHES.update(saved)


def test_a4w4_split_k_call_keeps_no_record():
    if not _a4w4_gfx950():
        pytest.skip("needs a gfx950 GPU and FlyDSL")
    from aiter.ops import gemm_op_a4w4

    ops = _a4_operands(48)
    saved = dict(gemm_op_a4w4._A4W4_FLYDSL_LAUNCHES)
    try:
        split, _ = _a4_run(*ops, _A4_LA.replace("_sk1_la", "_sk2"), fresh=True)
        assert not gemm_op_a4w4._A4W4_FLYDSL_LAUNCHES
        whole, _ = _a4_run(*ops, _A4_LA.removesuffix("_la"), fresh=True)
        assert len(gemm_op_a4w4._A4W4_FLYDSL_LAUNCHES) == 1
        assert split is not None and split.shape == whole.shape
        assert not torch.isnan(split.float()).any().item()
    finally:
        gemm_op_a4w4._A4W4_FLYDSL_LAUNCHES.clear()
        gemm_op_a4w4._A4W4_FLYDSL_LAUNCHES.update(saved)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(pytest.main([__file__, "-v"]))
