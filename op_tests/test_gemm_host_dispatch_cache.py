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

The first two and the routing contract run on CPU; the numerical checks run
on any GPU whose arch has the kernel and skip elsewhere.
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


def test_gfx1250_validation_and_device_specialization_keys(monkeypatch):
    """gfx1250 launchers validate GPU placement, shapes, strides, and c_pad, and key JIT caches by device."""
    from types import SimpleNamespace

    from aiter.aot.flydsl.dry_run import dry_run
    from aiter.ops.flydsl import batched_gemm_a8w8_gfx1250 as bmm
    from aiter.ops.flydsl import bpreshuffle_gemm_gfx1250 as ptpc
    from aiter.ops.flydsl import mxfp8_bpreshuffle_gemm_gfx1250 as mxfp8

    ptpc_keys = []
    mx_keys = []
    bmm_keys = []
    for mod, sink in ((ptpc, ptpc_keys), (mxfp8, mx_keys), (bmm, bmm_keys)):
        monkeypatch.setattr(mod, "_lazy_import", lambda: None)
        monkeypatch.setattr(mod, "_ptr_arg", lambda t: t)
        monkeypatch.setattr(mod, "_fx", SimpleNamespace(Stream=lambda s: s))
        monkeypatch.setattr(
            mod,
            "_run_compiled",
            lambda exe, *args, specialization_key=None, _s=sink: _s.append(
                (args, specialization_key)
            ),
        )
    monkeypatch.setattr(bmm, "_check_e8m0", lambda *a, **kw: None)

    with dry_run("gfx1250", 256):
        x_back = torch.empty((16, 1024), dtype=dtypes.fp8, device="cuda")
        x_strided = x_back[:, ::2]
        x_pad = x_back[:, :512]
        w_ok = torch.empty((128, 512), dtype=dtypes.fp8, device="cuda")
        w_nc = torch.empty((512, 128), dtype=dtypes.fp8, device="cuda").t()
        sa = torch.empty((16,), dtype=torch.float32, device="cuda")
        sb = torch.empty((128,), dtype=torch.float32, device="cuda")
        out = torch.empty((16, 128), dtype=dtypes.bf16, device="cuda")

        # PTPC rejects strided XQ, non-contiguous WQ, cross-device tensors, bad Out shape.
        with pytest.raises(
            ValueError, match="XQ needs non-overlapping contiguous rows"
        ):
            ptpc.run_preshuffle_gemm_a8_gfx1250(
                x_strided,
                w_ok,
                sa,
                sb,
                out,
                16,
                64,
                128,
                num_buffers=2,
                m_warp=1,
                n_warp=2,
            )
        with pytest.raises(ValueError, match="WQ must be contiguous"):
            ptpc.run_preshuffle_gemm_a8_gfx1250(
                x_pad, w_nc, sa, sb, out, 16, 64, 128, num_buffers=2, m_warp=1, n_warp=2
            )
        with pytest.raises(ValueError, match="same GPU"):
            ptpc.run_preshuffle_gemm_a8_gfx1250(
                x_pad,
                w_ok,
                torch.empty((16,), dtype=torch.float32, device="cpu"),
                sb,
                out,
                16,
                64,
                128,
                num_buffers=2,
                m_warp=1,
                n_warp=2,
                split_k=4,
                fused_splitk=True,
            )
        with pytest.raises(ValueError, match="expected Out"):
            ptpc.run_gemm_a8w8_bpreshuffle_gfx1250(
                x_pad,
                w_ok,
                sa,
                sb,
                torch.empty((15, 128), dtype=dtypes.bf16, device="cuda"),
                "flydsl_bpreshuffle_wmma_t16x64x128_mw1_nw2_nb2_sk2_cm1_cn1_fsk",
            )
        with pytest.raises(ValueError, match="same GPU"):
            ptpc.reduce_splitk_partials_gfx1250(
                torch.empty((2, 16, 128), dtype=torch.float32, device="cpu"),
                out,
            )
        with pytest.raises(RuntimeError, match="not a multiple of cluster_m"):
            ptpc.run_preshuffle_gemm_a8_gfx1250(
                x_pad,
                w_ok,
                sa,
                sb,
                out,
                16,
                64,
                128,
                num_buffers=2,
                m_warp=1,
                n_warp=2,
                cluster_m=2,
            )

        # Row-padded XQ stays zero-copy and specialization_key carries XQ.device.
        ptpc.run_preshuffle_gemm_a8_gfx1250(
            x_pad, w_ok, sa, sb, out, 16, 64, 128, num_buffers=2, m_warp=1, n_warp=2
        )
        args_ptpc, key_ptpc = ptpc_keys[-1]
        assert key_ptpc[0] == x_pad.device
        assert args_ptpc[1].stride() == (1024, 1)

        # MXFP8 validates same-GPU, preshuffled A contiguity, c_pad alignment, and device keys.
        m, n, k = 256, 1024, 1024
        xq = torch.empty((m, k), dtype=dtypes.fp8, device="cuda")
        wq = torch.empty((n, k), dtype=dtypes.fp8, device="cuda")
        xs = torch.empty((m, k // 128), dtype=dtypes.fp8_e8m0, device="cuda")
        ws = torch.empty((n // 128, k // 128), dtype=dtypes.fp8_e8m0, device="cuda")
        y = torch.empty((m, n), dtype=dtypes.bf16, device="cuda")
        with pytest.raises(ValueError, match="same GPU"):
            mxfp8.run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250(
                xq,
                wq,
                xs.cpu(),
                ws,
                y,
                "flydsl_mxfp8_128_bpreshuffle_wmma_t64x128x128_mw2_nw2_nb2_sk1_cm1_cn1",
            )
        with pytest.raises(ValueError, match="16-byte aligned"):
            mxfp8.run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250(
                xq,
                wq,
                xs,
                ws,
                y,
                "flydsl_mxfp8_128_bpreshuffle_wmma_t64x128x128_mw2_nw2_nb2_sk1_cm1_cn1_cp4",
            )
        xq_pad = torch.empty((m, k + 128), dtype=dtypes.fp8, device="cuda")[:, :k]
        with pytest.raises(ValueError, match="preshuffled A must be contiguous"):
            mxfp8.run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250(
                xq_pad,
                wq,
                xs,
                ws,
                y,
                "flydsl_mxfp8_128_bpreshuffle_compute_wmma_t256x256x128_mw2_nw2_nb4_sk1_cm1_cn2_apre",
                a_is_preshuffled=True,
            )
        mxfp8.run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250(
            xq_pad,
            wq,
            xs,
            ws,
            y,
            "flydsl_mxfp8_128_bpreshuffle_compute_wmma_t256x256x128_mw2_nw2_nb4_sk1_cm1_cn2",
        )
        mxfp8.run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250(
            xq_pad,
            wq,
            xs,
            ws,
            y,
            "flydsl_mxfp8_128_bpreshuffle_wmma_t64x128x128_mw2_nw2_nb2_sk1_cm1_cn1",
        )
        assert mx_keys[-2][1][0] == xq_pad.device and mx_keys[-1][1][0] == xq_pad.device

        # Batched MX32 & MX128 specialization keys carry XQ.device.
        bm, bb, bn, bk = 16, 2, 256, 512
        bx = torch.empty((bm, bb, bk), dtype=dtypes.fp8, device="cuda")
        bw = torch.empty((bb, bn, bk), dtype=dtypes.fp8, device="cuda")
        bo = torch.empty((bm, bb, bn), dtype=dtypes.bf16, device="cuda")
        bmm.run_bmm_a8w8_mxfp8_32_gfx1250(
            bx,
            bw,
            torch.empty((bm, bb, bk // 32), dtype=dtypes.fp8_e8m0, device="cuda"),
            torch.empty((bb, bn, bk // 32), dtype=dtypes.fp8_e8m0, device="cuda"),
            bo,
        )
        bmm.run_bmm_a8w8_mxfp8_128_gfx1250(
            bx,
            bw,
            torch.empty((bm, bb, bk // 128), dtype=dtypes.fp8_e8m0, device="cuda"),
            torch.empty(
                (bb, bn // 128, bk // 128), dtype=dtypes.fp8_e8m0, device="cuda"
            ),
            bo,
        )
        assert bmm_keys[-2][1][0] == bx.device and bmm_keys[-1][1][0] == bx.device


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
