# SPDX-License-Identifier: MIT
"""Single-allocation placement and dynamic dispatch, no GPU required."""

import pytest
import torch

from aiter.ops.flydsl.iod_gemm import (
    _BLOCK_PROFILES,
    BLOCK_LAYOUTS,
    GRAN,
    LAYOUT_KIND,
    PlacedWeight,
    block_profile,
)
from aiter.ops.flydsl.iod_linear import (
    _pack_in_place,
    allocate_weight,
    iod_linear,
    pack_weight_,
)
from aiter.ops.shuffle import shuffle_weight


def test_iod_row_pipeline_guards():
    from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import gemm_a8w8_k_pipe_valid

    # M=512, N=4096, K=1280: the IOD panel uses rows on a quadrant tile.
    tile = (64, 128, 256, 2, 2)
    assert not gemm_a8w8_k_pipe_valid(*tile, 2)
    assert gemm_a8w8_k_pipe_valid(*tile, 2, force_row=True)
    assert not gemm_a8w8_k_pipe_valid(*tile, 3, force_row=True)
    assert not gemm_a8w8_k_pipe_valid(*tile, 2, is_mxscale=False, force_row=True)


@pytest.mark.parametrize("unit", [128, 256])
def test_pack_preserves_storage(unit):
    # More than one slab, unoccupied granules and cycles crossing slab boundaries.
    width, k = GRAN // unit, 1024
    n = width * 24
    count = n * k // GRAN
    gen = torch.Generator().manual_seed(983)
    buf = torch.randint(256, ((count + 7) * GRAN,), dtype=torch.uint8, generator=gen)
    index = torch.randperm(count + 7, generator=gen)[:count]
    expected = shuffle_weight(buf[: n * k].view(n, k).clone())
    expected = expected.view(n // width, width // 16, k // unit, unit * 16)
    before = buf.data_ptr()
    _pack_in_place(buf, (n, k), unit, index)
    assert buf.data_ptr() == before
    assert torch.equal(
        buf.view(-1, GRAN)[index], expected.transpose(1, 2).reshape(-1, GRAN)
    )


@pytest.mark.parametrize("nk", BLOCK_LAYOUTS)
def test_all_m_share_one_placement(nk):
    unit, stripe = BLOCK_LAYOUTS[nk]
    storage = torch.empty(0, dtype=torch.uint8)
    b = PlacedWeight(
        storage,
        nk,
        42,
        unit,
        high=3,
        stripe=stripe,
        k4=LAYOUT_KIND[nk] == "k4",
        rotate=LAYOUT_KIND[nk] == "rotate",
    )
    for m in {1, 3, 127, 255, 256, 257, 511, 8193} | {
        m for m, n, k in _BLOCK_PROFILES if (n, k) == nk
    }:
        name, launch = block_profile(m, b)
        assert name.startswith("flydsl_")
        assert launch.storage is b.storage
        assert (launch.k4, launch.rotate) == (b.k4, b.rotate)
        assert (launch.phases, launch.high, launch.unit, launch.stripe) == (
            42,
            3,
            unit,
            stripe,
        )


def test_reject_mismatched_layout(monkeypatch):
    nk = (5120, 8192)
    unit, stripe = BLOCK_LAYOUTS[nk]
    b = PlacedWeight(torch.empty(0), nk, 42, unit, stripe=stripe, k4=True)
    monkeypatch.setitem(LAYOUT_KIND, nk, "rotate")
    with pytest.raises(ValueError, match="incompatible"):
        block_profile(576, b)


@pytest.mark.parametrize("nk", [(4096, 1280), (5120, 2048), (8192, 1280)])
def test_short_k_fallback(nk):
    unit, stripe = BLOCK_LAYOUTS[nk]
    b = PlacedWeight(torch.empty(0), nk, 0, unit, stripe=stripe)
    for m in (1, 257, 513):
        name, launch = block_profile(m, b)
        tile_k = int(name.split("_t")[1].split("_")[0].split("x")[2])
        buffers = int(name.split("_nb")[1].split("_")[0])
        assert tile_k == unit and nk[1] % tile_k == 0
        assert nk[1] // tile_k >= buffers
        assert launch.order == 1


def test_iod_opt_in(monkeypatch):
    monkeypatch.delenv("AITER_FLYDSL_IOD_PLACE", raising=False)
    assert allocate_weight((8, 1024, 4096), torch.float8_e4m3fn, "cuda") is None
    assert allocate_weight((1792, 5120), torch.float8_e4m3fn, "cuda") is None
    monkeypatch.setenv("AITER_FLYDSL_IOD_PLACE", "1")
    assert allocate_weight((4, 1024, 4096), torch.float8_e4m3fn, "cuda") is None
    assert allocate_weight((1792, 5120), torch.bfloat16, "cuda") is None
    assert allocate_weight((256, 5120), torch.float8_e4m3fn, "cuda") is None
    assert allocate_weight((1792, 5120), torch.float8_e4m3fn, "cpu") is None


def test_reject_relocated_weight():
    dummy = torch.empty(1)
    with pytest.raises(RuntimeError, match="moved"):
        iod_linear(dummy, dummy, dummy, dummy, 0, 0, 0)


def test_wo_a_batch(monkeypatch):
    if not torch.cuda.is_available() or not getattr(
        torch.cuda.get_device_properties(0), "gcnArchName", ""
    ).startswith("gfx1250"):
        pytest.skip("requires gfx1250")
    from aiter import dtypes
    from aiter.ops.batched_gemm_op_a8w8 import batched_gemm_a8w8_mxscale_bpreshuffle

    monkeypatch.setenv("AITER_FLYDSL_IOD_PLACE", "1")
    b, n, k = 8, 1024, 4096
    w = allocate_weight((b, n, k), dtypes.fp8, "cuda")
    w.copy_(torch.randn(w.shape, device="cuda", dtype=torch.bfloat16))
    stock = shuffle_weight(w, layout=(16, 16))
    address = w.data_ptr()
    meta = pack_weight_(w)
    assert w.data_ptr() == address

    def scales(shape):
        return torch.randint(122, 128, shape, device="cuda", dtype=torch.uint8).view(
            dtypes.fp8_e8m0
        )

    ws = scales((b, n // 32, k // 32))
    for m in (512, 576, 129):
        x = torch.randn(m, b, k, device="cuda", dtype=torch.bfloat16).to(dtypes.fp8)
        xs = scales((m, b, k // 32))
        ref = batched_gemm_a8w8_mxscale_bpreshuffle(x, stock, xs, ws)
        actual = iod_linear(x, w, xs, ws, *meta)
        assert actual.shape == (m, b, n)
        if m in (512, 576):
            assert torch.equal(actual, ref)
        else:
            assert (actual.float() - ref.float()).norm() < 0.006 * ref.float().norm()
