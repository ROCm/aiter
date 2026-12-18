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


def test_ptpc_sweep_rejects_explicit_partials():
    from aiter.ops.flydsl.bpreshuffle_gemm_gfx1250 import (
        run_gemm_a8w8_bpreshuffle_gfx1250,
    )

    m, n, k = 16, 24576, 512
    name = "flydsl_bpreshuffle_wmma_t32x128x512_mw1_nw1_nb2_sk1_cm1_cn1_ps1"
    with torch.device("meta"):
        x = torch.empty(m, k, dtype=torch.float8_e4m3fn)
        w = torch.empty(n, k, dtype=x.dtype)
        sa, sb = torch.empty(m, 1), torch.empty(n, 1)
        out = torch.empty(m, n, dtype=torch.bfloat16)
        partials = torch.empty(1, m, n)
    with pytest.raises(RuntimeError, match="partials needs split_k > 1"):
        run_gemm_a8w8_bpreshuffle_gfx1250(x, w, sa, sb, out, name, partials=partials)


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


def test_ptpc_default_matches_catalog_order():
    from aiter.aot.flydsl.dry_run import dry_run

    with dry_run("gfx1250", 256):
        from aiter.ops.flydsl.gemm_tune import (
            flydsl_gemm_a8w8_bpreshuffle_wmma_common as ptpc,
        )

        for m, n, k in (
            (1, 24576, 512),
            (33, 256, 128),
            (16383, 16384, 512),
            (16384, 24576, 512),
            (16385, 16384, 512),
            (2, 16, 96),
        ):
            want_tm = min(256, max(16, 1 << (m - 1).bit_length()))
            fits = [
                ki
                for ki in ptpc.kernels_list.values()
                if not ki.n_sweep and ptpc.kernel_fits_shape(ki, m, n, k)
            ]
            best = min(
                fits,
                key=lambda ki: (abs(ki.tile_m - want_tm), -ki.tile_n, -ki.tile_k),
                default=None,
            )
            assert ptpc.default_kernel_name(m, n, k) == (best.name if best else None)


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


def test_gfx1250_specialization_keys_include_device_and_offset(monkeypatch):
    """JIT specialization keys include XQ.device, and FakeTensor storage_offset sets a_scale_unaligned."""
    from types import SimpleNamespace

    from aiter.aot.flydsl.dry_run import dry_run
    from aiter.ops.flydsl import bpreshuffle_gemm_gfx1250 as ptpc
    from aiter.ops.flydsl import mxfp8_bpreshuffle_gemm_gfx1250 as mxfp8

    ptpc_keys = []
    mx_keys = []
    monkeypatch.setattr(ptpc, "_lazy_import", lambda: None)
    monkeypatch.setattr(ptpc, "_ptr_arg", lambda t: t)
    monkeypatch.setattr(ptpc, "_fx", SimpleNamespace(Stream=lambda s: s))
    monkeypatch.setattr(
        ptpc,
        "_run_compiled",
        lambda exe, *args, specialization_key=None: ptpc_keys.append(
            (args, specialization_key)
        ),
    )
    monkeypatch.setattr(mxfp8, "_lazy_import", lambda: None)
    monkeypatch.setattr(mxfp8, "_ptr_arg", lambda t: t)
    monkeypatch.setattr(mxfp8, "_data_ptr", lambda t: 0)
    monkeypatch.setattr(mxfp8, "_fx", SimpleNamespace(Stream=lambda s: s))
    monkeypatch.setattr(
        mxfp8,
        "_run_compiled",
        lambda exe, *args, specialization_key=None: mx_keys.append(specialization_key),
    )

    with dry_run("gfx1250", 256):
        # Issue #1 + #2: PTPC rejects strided XQ / non-contiguous WQ (no silent copy),
        # keeps zero-copy padded-row XQ, and includes XQ.device in specialization_key.
        x_back = torch.empty((16, 1024), dtype=dtypes.fp8, device="cuda")
        x_strided = x_back[:, ::2]
        w_nc = torch.empty((512, 128), dtype=dtypes.fp8, device="cuda").t()
        x_pad = x_back[:, :512]
        w_ok = torch.empty((128, 512), dtype=dtypes.fp8, device="cuda")
        sa = torch.empty((16,), dtype=torch.float32, device="cuda")
        sb = torch.empty((128,), dtype=torch.float32, device="cuda")
        out = torch.empty((16, 128), dtype=dtypes.bf16, device="cuda")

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

        # Padded-row XQ keeps zero-copy stride(0) == 1024 and carries XQ.device in key.
        ptpc.run_preshuffle_gemm_a8_gfx1250(
            x_pad, w_ok, sa, sb, out, 16, 64, 128, num_buffers=2, m_warp=1, n_warp=2
        )
        args1, key1 = ptpc_keys[-1]
        assert key1[0] == x_pad.device
        assert args1[1].stride() == (1024, 1)

        # Issue #1 + #5: MX128 compute & generic keys include XQ.device, and FakeTensor
        # 1-byte storage_offset flips a_scale_unaligned while keeping [-3] == c_vmem_store.
        m, n, k = 256, 1024, 1024
        xq = torch.empty((m, k), dtype=dtypes.fp8, device="cuda")
        wq = torch.empty((n, k), dtype=dtypes.fp8, device="cuda")
        ws = torch.empty((n // 128, k // 128), dtype=dtypes.fp8_e8m0, device="cuda")
        y = torch.empty((m, n), dtype=dtypes.bf16, device="cuda")
        xs_aligned = torch.empty((m, k // 128), dtype=dtypes.fp8_e8m0, device="cuda")
        xs_offset = torch.empty(
            (m * (k // 128) + 1,), dtype=dtypes.fp8_e8m0, device="cuda"
        )[1:].view(m, k // 128)
        mxfp8.run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250(
            xq,
            wq,
            xs_aligned,
            ws,
            y,
            "flydsl_mxfp8_128_bpreshuffle_compute_wmma_t256x256x128_mw2_nw2_nb4_sk1_cm1_cn2",
        )
        mxfp8.run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250(
            xq,
            wq,
            xs_offset,
            ws,
            y,
            "flydsl_mxfp8_128_bpreshuffle_compute_wmma_t256x256x128_mw2_nw2_nb4_sk1_cm1_cn2",
        )
        mxfp8.run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250(
            xq,
            wq,
            xs_aligned,
            ws,
            y,
            "flydsl_mxfp8_128_bpreshuffle_wmma_t64x128x128_mw2_nw2_nb2_sk1_cm1_cn1",
        )
        k_aligned, k_offset, k_generic = mx_keys[-3:]
        assert k_aligned[0] == xq.device and k_offset[0] == xq.device
        assert k_generic[0] == xq.device
        assert k_aligned[-5] is False and k_offset[-5] is True
        assert k_aligned[-3] is False and k_offset[-3] is False

        # Batched MX32 & MX128 generic specialization keys include XQ.device.
        bmm_keys = []
        monkeypatch.setattr(bmm, "_lazy_import", lambda: None)
        monkeypatch.setattr(bmm, "_check_e8m0", lambda *a, **kw: None)
        monkeypatch.setattr(bmm, "_ptr_arg", lambda t: t)
        monkeypatch.setattr(bmm, "_fx", SimpleNamespace(Stream=lambda s: s))
        monkeypatch.setattr(
            bmm,
            "_run_compiled",
            lambda exe, *args, specialization_key=None: bmm_keys.append(
                specialization_key
            ),
        )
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
        assert bmm_keys[-2][0] == bx.device and bmm_keys[-1][0] == bx.device

        # Preshuffled A must be fully contiguous (reject row padding); row-major A keeps row padding.
        x_apre_pad = torch.empty((80, 144), dtype=dtypes.fp8, device="cuda")[:, :128]
        w128 = torch.empty((256, 128), dtype=dtypes.fp8, device="cuda")
        xs128 = torch.empty((80, 1), dtype=dtypes.fp8_e8m0, device="cuda")
        ws128 = torch.empty((2, 1), dtype=dtypes.fp8_e8m0, device="cuda")
        y128 = torch.empty((80, 256), dtype=dtypes.bf16, device="cuda")
        with pytest.raises(ValueError, match="preshuffled A must be contiguous"):
            mxfp8.run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250(
                x_apre_pad,
                w128,
                xs128,
                ws128,
                y128,
                mxfp8.K128_SWEEP_NAME,
                a_is_preshuffled=True,
            )
        # Row-major padded A still succeeds.
        mxfp8.run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250(
            x_apre_pad, w128, xs128, ws128, y128, mxfp8.K128_SWEEP_NAME
        )

        # Padded-K PTPC untuned fallback must pick a tile matching w_k (640), not logical k (512).
        picked = []
        monkeypatch.setattr(gemm_op_a8w8, "_bpreshuffle_config", lambda *_: None)
        monkeypatch.setattr(
            gemm_op_a8w8,
            "gemm_a8w8_bpreshuffle_flydsl",
            lambda XQ, WQ, xs, ws, Y, cfg, bias: picked.append(
                (XQ.shape[1], cfg["kernelName"])
            )
            or Y,
        )
        xq_padk = torch.empty((16, 512), dtype=dtypes.fp8, device="cuda")
        wq_padk = torch.empty((24576, 640), dtype=dtypes.fp8, device="cuda")
        y_padk = torch.empty((16, 24576), dtype=dtypes.bf16, device="cuda")
        gemm_op_a8w8._gemm_a8w8_bpreshuffle_into(
            xq_padk,
            wq_padk,
            torch.empty((16, 1), dtype=torch.float32, device="cuda"),
            torch.empty((24576, 1), dtype=torch.float32, device="cuda"),
            y_padk,
            None,
        )
        assert len(picked) == 1 and picked[0][0] == 640
        cfg_padk = ptpc.parse_wmma_kernel_name(picked[0][1])
        assert (
            cfg_padk is not None
            and 640 % (cfg_padk["split_k"] * cfg_padk["tile_k"]) == 0
        )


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
