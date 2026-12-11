# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter import dtypes
from aiter.ops import gemm_op_a8w8 as gemm_mod
from aiter.ops.triton.gemm.basic import gemm_a8w8_blockscale as triton_mod

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="a8w8 blockscale fallback tests require a CUDA/HIP device",
)

BLOCK = 128
N, K = 2560, 1280
CK_CONFIG = {"libtype": "ck", "splitK": 0, "kernelName": "tuned_kernel"}
SPLIT_K_CONFIG = {"libtype": "ck", "splitK": 2, "kernelName": "tuned_kernel"}
MIN_M_BY_GFX = gemm_mod._BLOCKSCALE_TRITON_FALLBACK_MIN_M
NO_THRESHOLD_GFX = sorted(
    gemm_mod._BLOCKSCALE_HIP_PREBUILT_ARCHES - MIN_M_BY_GFX.keys()
)

GFX = gemm_mod.get_gfx() if torch.cuda.is_available() else None
MIN_M = MIN_M_BY_GFX.get(GFX)
needs_threshold = pytest.mark.skipif(MIN_M is None, reason="no threshold for this arch")


def dispatch(monkeypatch, m, config=None, gfx=None, dtype=dtypes.bf16, k=K):
    reached = []

    def label(name, kwargs):
        split_k = kwargs.get("splitK", 0)
        return f"{name}/sk{split_k}" if split_k else name

    def fake_ck(XQ, WQ, x_scale, w_scale, Y, **kwargs):
        reached.append(label("ck_tuned" if kwargs.get("kernelName") else "ck", kwargs))
        return Y

    def fake_backend(name):
        def run(XQ, WQ, x_scale, w_scale, Y, *args, **kwargs):
            reached.append(label(name, kwargs))
            return Y

        return run

    def fake_triton(xq, wq, x_scale, w_scale, dtype=dtypes.bf16, **kwargs):
        reached.append("triton")
        return torch.empty(xq.shape[0], wq.shape[0], dtype=dtype, device=xq.device)

    monkeypatch.setattr(gemm_mod, "gemm_a8w8_blockscale_ck", fake_ck)
    monkeypatch.setattr(gemm_mod, "gemm_a8w8_blockscale_cktile", fake_backend("cktile"))
    monkeypatch.setattr(gemm_mod, "gemm_a8w8_blockscale_flydsl", fake_backend("flydsl"))
    monkeypatch.setattr(triton_mod, "gemm_a8w8_blockscale", fake_triton)
    monkeypatch.setattr(gemm_mod, "get_CKGEMM_config", lambda *a, **kw: config)
    if gfx is not None:
        monkeypatch.setattr(gemm_mod, "get_gfx", lambda: gfx)

    xq = torch.zeros((m, k), device="cuda", dtype=dtypes.fp8)
    wq = torch.zeros((N, k), device="cuda", dtype=dtypes.fp8)
    x_scale = torch.ones((m, k // BLOCK), device="cuda", dtype=torch.float32)
    w_scale = torch.ones((N // BLOCK, k // BLOCK), device="cuda", dtype=torch.float32)
    gemm_mod.gemm_a8w8_blockscale(xq, wq, x_scale, w_scale, dtype)

    assert len(reached) == 1, f"expected one kernel call, got {reached}"
    return reached[0]


@needs_threshold
@pytest.mark.parametrize("delta", [0, 1, 4096])
def test_gemm_a8w8_blockscale_leaves_ck_for_untuned_at_or_above_threshold(
    monkeypatch, delta
):
    # gfx950 runs the FlyDSL 8-wave kernel there, where it fits the shape (K a
    # multiple of 256), for the output dtype it was measured with, and once
    # the launch has a K block of work for each wave (4096 more rows do it).
    busy_8wave = "flydsl" if GFX == "gfx950" and delta == 4096 else "triton"
    assert dispatch(monkeypatch, MIN_M + delta) == busy_8wave
    assert dispatch(monkeypatch, MIN_M + delta, k=K + BLOCK) == "triton"
    assert dispatch(monkeypatch, MIN_M + delta, dtype=dtypes.fp16) == "triton"


@needs_threshold
@pytest.mark.parametrize("delta", [1, 128])
def test_gemm_a8w8_blockscale_uses_ck_for_untuned_below_threshold(monkeypatch, delta):
    assert dispatch(monkeypatch, MIN_M - delta) == "ck"


@needs_threshold
@pytest.mark.parametrize("delta", [0, 4096])
def test_gemm_a8w8_blockscale_uses_ck_for_tuned_above_threshold(monkeypatch, delta):
    assert dispatch(monkeypatch, MIN_M + delta, config=CK_CONFIG) == "ck_tuned"


@needs_threshold
@pytest.mark.parametrize("libtype, tuned", [("ck", "ck_tuned"), ("cktile", "cktile")])
@pytest.mark.parametrize("delta", [-1, 0])
def test_gemm_a8w8_blockscale_drops_split_k_for_fp16(
    monkeypatch, libtype, tuned, delta
):
    m = MIN_M + delta
    split_k = {**SPLIT_K_CONFIG, "libtype": libtype}
    assert dispatch(monkeypatch, m, config=split_k, dtype=dtypes.fp16) == tuned
    assert dispatch(monkeypatch, m, config=split_k) == f"{tuned}/sk2"


@pytest.mark.parametrize("gfx", NO_THRESHOLD_GFX)
def test_gemm_a8w8_blockscale_uses_ck_on_arch_without_threshold(monkeypatch, gfx):
    assert dispatch(monkeypatch, 65536, gfx=gfx) == "ck"


@pytest.mark.parametrize(
    "m, n, k, preshuffle, tile",
    [
        # plain B: the 8-wave kernel from the Triton threshold up, where it fits
        # and its workgroups hold a K block of work for each of 4 x 256 waves
        (384, 14336, 1280, False, "8w_256x256x128"),
        (384, 12800, 1280, False, None),
        (383, 14336, 1280, False, None),
        (4096, 2560, 1408, False, None),
        # preshuffled B, one 16-row block: the widest tile that keeps 4 waves
        # on each of 256 CUs, else the narrowest
        (1, 2560, 1280, True, "1w_16x16x128"),
        (16, 32768, 1280, True, "1w_16x32x128"),
        (16, 65536, 1280, True, "1w_16x64x128"),
        (17, 65536, 1280, True, None),
        (255, 65536, 1280, True, None),
        # preshuffled B, full 8-wave tiles with 4 waves a CU (128 workgroups)
        # and a K block of work for each wave
        (256, 32768, 1280, True, "8w_256x256x128"),
        (256, 32512, 1280, True, None),
        (4096, 2048, 1280, True, "8w_256x256x128"),
        (4096, 1792, 1280, True, None),
        (4096, 2048, 1408, True, None),
        (4096, 4096, 512, True, "8w_256x256x128"),
        (4096, 2048, 512, True, None),
    ],
)
def test_flydsl_blockscale_untuned_kernel(m, n, k, preshuffle, tile):
    name = gemm_mod._flydsl_blockscale_untuned_kernel(m, n, k, preshuffle, 256)
    if tile is None:
        assert name is None
    else:
        assert name == f"flydsl_blockscale_{tile}_F8_F8_B16_ps{int(preshuffle)}"


@pytest.mark.skipif(GFX != "gfx950", reason="the FlyDSL default is gfx950's")
@pytest.mark.parametrize(
    "m, n, flydsl",
    [
        (1, 2560, True),
        (16, 2560, True),
        (17, 2560, False),
        (2048, 4096, True),
        (2048, 2560, False),
    ],
)
def test_gemm_a8w8_blockscale_bpreshuffle_untuned_matches_ck(monkeypatch, m, n, flydsl):
    from aiter.ops.shuffle import shuffle_weight

    gen = torch.Generator(device="cuda").manual_seed(0)

    def rand(*shape):
        return torch.rand(shape, generator=gen, device="cuda", dtype=torch.float32)

    xq = (rand(m, K) / 4).to(dtypes.fp8)
    wq = shuffle_weight((rand(n, K) / 4).to(dtypes.fp8), layout=(16, 16))
    # the preshuffled op takes x_scale column-major
    x_scale = rand(m, K // BLOCK).transpose(0, 1).contiguous().view(m, -1)
    w_scale = rand(n // BLOCK, K // BLOCK)
    expected = torch.empty(m, n, dtype=dtypes.bf16, device="cuda")
    gemm_mod.gemm_a8w8_blockscale_bpreshuffle_ck(xq, wq, x_scale, w_scale, expected)

    ran = []
    run_flydsl = gemm_mod.gemm_a8w8_blockscale_flydsl

    def counted(*args, **kwargs):
        ran.append(args[5]["kernelName"])
        return run_flydsl(*args, **kwargs)

    monkeypatch.setattr(gemm_mod, "gemm_a8w8_blockscale_flydsl", counted)
    monkeypatch.setattr(gemm_mod, "get_CKGEMM_config", lambda *a, **kw: None)
    routed = gemm_mod.gemm_a8w8_blockscale_bpreshuffle(
        xq, wq, x_scale, w_scale, dtypes.bf16
    )

    assert bool(ran) == flydsl, ran
    torch.testing.assert_close(routed, expected, rtol=2e-2, atol=2e-2)


@needs_threshold
@pytest.mark.parametrize("delta", [0, 4096])
def test_gemm_a8w8_blockscale_untuned_fallback_matches_ck(monkeypatch, delta):
    # Triton at the threshold; 4096 rows up gfx950 runs the FlyDSL 8-wave kernel
    gen = torch.Generator(device="cuda").manual_seed(0)

    def rand(*shape):
        return torch.rand(shape, generator=gen, device="cuda", dtype=torch.float32)

    m = MIN_M + delta
    xq = (rand(m, K) / 4).to(dtypes.fp8)
    wq = (rand(N, K) / 4).to(dtypes.fp8)
    x_scale = rand(m, K // BLOCK)
    w_scale = rand(N // BLOCK, K // BLOCK)

    monkeypatch.setattr(gemm_mod, "get_CKGEMM_config", lambda *a, **kw: None)
    routed = gemm_mod.gemm_a8w8_blockscale(xq, wq, x_scale, w_scale, dtypes.bf16)
    expected = torch.empty(m, N, dtype=dtypes.bf16, device="cuda")
    gemm_mod.gemm_a8w8_blockscale_ck(xq, wq, x_scale, w_scale, expected)

    torch.testing.assert_close(routed, expected, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
