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

MIN_M = MIN_M_BY_GFX.get(gemm_mod.get_gfx() if torch.cuda.is_available() else None)
needs_threshold = pytest.mark.skipif(MIN_M is None, reason="no threshold for this arch")


def dispatch(monkeypatch, m, config=None, gfx=None, dtype=dtypes.bf16):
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

    xq = torch.zeros((m, K), device="cuda", dtype=dtypes.fp8)
    wq = torch.zeros((N, K), device="cuda", dtype=dtypes.fp8)
    x_scale = torch.ones((m, K // BLOCK), device="cuda", dtype=torch.float32)
    w_scale = torch.ones((N // BLOCK, K // BLOCK), device="cuda", dtype=torch.float32)
    gemm_mod.gemm_a8w8_blockscale(xq, wq, x_scale, w_scale, dtype)

    assert len(reached) == 1, f"expected one kernel call, got {reached}"
    return reached[0]


@needs_threshold
@pytest.mark.parametrize("delta", [0, 1, 4096])
def test_gemm_a8w8_blockscale_uses_triton_for_untuned_at_or_above_threshold(
    monkeypatch, delta
):
    assert dispatch(monkeypatch, MIN_M + delta) == "triton"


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


@needs_threshold
def test_gemm_a8w8_blockscale_triton_fallback_matches_ck():
    gen = torch.Generator(device="cuda").manual_seed(0)

    def rand(*shape):
        return torch.rand(shape, generator=gen, device="cuda", dtype=torch.float32)

    xq = (rand(MIN_M, K) / 4).to(dtypes.fp8)
    wq = (rand(N, K) / 4).to(dtypes.fp8)
    x_scale = rand(MIN_M, K // BLOCK)
    w_scale = rand(N // BLOCK, K // BLOCK)

    routed = gemm_mod.gemm_a8w8_blockscale(xq, wq, x_scale, w_scale, dtypes.bf16)
    expected = torch.empty(MIN_M, N, dtype=dtypes.bf16, device="cuda")
    gemm_mod.gemm_a8w8_blockscale_ck(xq, wq, x_scale, w_scale, expected)

    torch.testing.assert_close(routed, expected, rtol=2e-2, atol=2e-2)


def _decode_dispatch(
    monkeypatch, m, n, k, config=None, gfx="gfx950", dtype=dtypes.bf16, decode_ok=True
):
    """Record which backend ``gemm_a8w8_blockscale`` reaches at a small M.

    The decode launcher itself needs gfx950 and real FlyDSL compilation; these
    cases stub its gate/launch so they test the dispatch order on any CUDA
    device.
    """
    import aiter.ops.flydsl.gemm_a8w8_blockscale as decode_mod

    reached = []
    monkeypatch.setattr(gemm_mod, "get_CKGEMM_config", lambda *a, **kw: config)
    monkeypatch.setattr(gemm_mod, "get_gfx", lambda: gfx)
    monkeypatch.setattr(
        gemm_mod,
        "gemm_a8w8_blockscale_ck",
        lambda XQ, WQ, x_scale, w_scale, Y, **kw: reached.append("ck") or Y,
    )
    monkeypatch.setattr(
        triton_mod,
        "gemm_a8w8_blockscale",
        lambda xq, wq, x_scale, w_scale, dtype=dtypes.bf16, **kw: (
            reached.append("triton")
            or torch.empty(xq.shape[0], wq.shape[0], dtype=dtype, device=xq.device)
        ),
    )
    monkeypatch.setattr(decode_mod, "decode_supported", lambda *a, **kw: decode_ok)
    monkeypatch.setattr(
        decode_mod,
        "run_gemm_a8w8_blockscale_decode",
        lambda XQ, WQ, x_scale, w_scale, Out: reached.append("decode") or Out,
    )
    xq = torch.zeros((m, k), device="cuda", dtype=dtypes.fp8)
    wq = torch.zeros((n, k), device="cuda", dtype=dtypes.fp8)
    x_scale = torch.ones((m, k // BLOCK), device="cuda", dtype=torch.float32)
    w_scale = torch.ones(
        (-(-n // BLOCK), k // BLOCK), device="cuda", dtype=torch.float32
    )
    gemm_mod.gemm_a8w8_blockscale(xq, wq, x_scale, w_scale, dtype)
    assert len(reached) == 1, f"expected one backend call, got {reached}"
    return reached[0]


def test_blockscale_decode_runs_for_untuned_small_m(monkeypatch):
    assert _decode_dispatch(monkeypatch, 8, 320, 2560) == "decode"


def test_blockscale_decode_keeps_a_tuned_row(monkeypatch):
    assert _decode_dispatch(monkeypatch, 8, 320, 2560, config=CK_CONFIG) == "ck"


def test_blockscale_decode_not_routed_for_fp16(monkeypatch):
    assert _decode_dispatch(monkeypatch, 8, 320, 2560, dtype=dtypes.fp16) == "ck"


def test_blockscale_decode_not_routed_on_other_gfx(monkeypatch):
    assert _decode_dispatch(monkeypatch, 8, 320, 2560, gfx="gfx942") == "ck"


def test_blockscale_decode_not_routed_above_m_max(monkeypatch):
    assert _decode_dispatch(monkeypatch, 33, 320, 2560) == "ck"


def test_blockscale_decode_not_routed_when_unsupported(monkeypatch):
    assert _decode_dispatch(monkeypatch, 8, 320, 2560, decode_ok=False) == "ck"


def _decode_dispatch_bpre(
    monkeypatch,
    m,
    n,
    k,
    gfx="gfx950",
    dtype=dtypes.bf16,
    decode_ok=True,
    config=None,
    out=None,
    scale_mode="row",
):
    """Record which backend ``gemm_a8w8_blockscale_bpreshuffle`` reaches.

    Mirrors ``_decode_dispatch`` for the op SGLang's gfx950 route calls: the
    weight is (16, 16)-preshuffled.  The launcher is stubbed; only the
    dispatch order is tested.
    """
    import aiter.ops.flydsl.gemm_a8w8_blockscale as decode_mod

    reached = []
    monkeypatch.setattr(gemm_mod, "get_gfx", lambda: gfx)
    monkeypatch.setattr(gemm_mod, "get_CKGEMM_config", lambda *a, **kw: config)
    monkeypatch.setattr(gemm_mod, "_hip_blockscale_supported", lambda: True)
    monkeypatch.setattr(
        gemm_mod,
        "gemm_a8w8_blockscale_bpreshuffle_ck",
        lambda XQ, WQ, x_scale, w_scale, Y, **kw: reached.append("ck") or Y,
    )
    monkeypatch.setattr(
        gemm_mod,
        "gemm_a8w8_blockscale_bpreshuffle_asm",
        lambda XQ, WQ, Y, x_scale, w_scale, **kw: reached.append("asm") or Y,
    )
    monkeypatch.setattr(
        gemm_mod,
        "gemm_a8w8_blockscale_bpreshuffle_cktile",
        lambda XQ, WQ, x_scale, w_scale, Y, **kw: (reached.append("cktile") or Y),
    )
    monkeypatch.setattr(
        gemm_mod,
        "gemm_a8w8_blockscale_flydsl",
        lambda XQ, WQ, x_scale, w_scale, Y, cfg, **kw: (reached.append("flydsl") or Y),
    )
    monkeypatch.setattr(decode_mod, "decode_supported", lambda *a, **kw: decode_ok)
    monkeypatch.setattr(
        decode_mod,
        "run_gemm_a8w8_blockscale_decode",
        lambda XQ, WQ, x_scale, w_scale, Out, **kw: (
            reached.append(("decode", kw.get("preshuffle_b"))) or Out
        ),
    )
    xq = torch.zeros((m, k), device="cuda", dtype=dtypes.fp8)
    wq = torch.zeros((n, k), device="cuda", dtype=dtypes.fp8)
    if scale_mode == "strided":
        # Right number of elements, but not one of the layouts the decode
        # kernel reads; the route must fall through to the existing backend.
        x_scale = torch.ones((m, 2 * (k // BLOCK)), device="cuda", dtype=torch.float32)[
            :, : k // BLOCK
        ]
    else:
        x_scale = torch.ones((m, k // BLOCK), device="cuda", dtype=torch.float32)
    w_scale = torch.ones(
        (-(-n // BLOCK), k // BLOCK), device="cuda", dtype=torch.float32
    )
    y = gemm_mod.gemm_a8w8_blockscale_bpreshuffle(
        xq, wq, x_scale, w_scale, dtype, out=out
    )
    if out is not None:
        assert y is out
    assert len(reached) == 1, f"expected one backend call, got {reached}"
    return reached[0]


def test_blockscale_bpre_decode_runs_at_small_m(monkeypatch):
    assert _decode_dispatch_bpre(monkeypatch, 8, 2048, 7168) == ("decode", True)


def test_blockscale_bpre_decode_not_routed_for_fp16(monkeypatch):
    assert _decode_dispatch_bpre(monkeypatch, 8, 2048, 7168, dtype=dtypes.fp16) == "ck"


def test_blockscale_bpre_decode_not_routed_on_other_gfx(monkeypatch):
    assert _decode_dispatch_bpre(monkeypatch, 8, 2048, 7168, gfx="gfx942") == "ck"


def test_blockscale_bpre_decode_not_routed_above_m_max(monkeypatch):
    assert _decode_dispatch_bpre(monkeypatch, 33, 2048, 7168) == "ck"
    assert _decode_dispatch_bpre(monkeypatch, 17, 2048, 7168) == "ck"
    # M=12, N=2048, K=7168 is rejected by the real decode_supported()
    # long-K gate; test_decode_gate_boundaries() covers it.  This helper stubs
    # decode_supported(), so it cannot observe that gate.


@pytest.mark.parametrize(
    "libtype,kernel_name",
    [
        ("ck", "tuned_ck"),
        ("asm", "tuned_asm"),
        ("cktile", "tuned_cktile"),
        ("flydsl", "flydsl_blockscale_8w_256x256x128_F8_F8_B16_ps1"),
    ],
)
def test_blockscale_bpre_decode_keeps_a_tuned_row(monkeypatch, libtype, kernel_name):
    config = {"libtype": libtype, "splitK": 0, "kernelName": kernel_name}
    assert _decode_dispatch_bpre(monkeypatch, 8, 2048, 7168, config=config) == libtype


def test_blockscale_bpre_decode_runs_with_out_buffer(monkeypatch):
    out = torch.empty((8, 2048), device="cuda", dtype=dtypes.bf16)
    assert _decode_dispatch_bpre(monkeypatch, 8, 2048, 7168, out=out) == (
        "decode",
        True,
    )


def test_blockscale_bpre_decode_falls_back_for_unreadable_scale(monkeypatch):
    assert (
        _decode_dispatch_bpre(monkeypatch, 8, 2048, 7168, scale_mode="strided") == "ck"
    )


def test_decode_scale_supported_layouts():
    from aiter.ops.flydsl.gemm_a8w8_blockscale import (
        _decode_xscale_transposed,
        decode_scale_supported,
    )

    m, n, k = 8, 2048, 7168
    kb = k // BLOCK
    row_major = torch.ones((m, kb), device="cuda", dtype=torch.float32)
    legacy = row_major.t().contiguous().view(m, kb)
    physical = row_major.t().contiguous()
    view = physical.t()
    flat = row_major.reshape(-1)
    w_scale = torch.ones((n // BLOCK, kb), device="cuda", dtype=torch.float32)
    # (tensor, plain transposed?, bpreshuffle transposed?)
    for x, plain, bpre in (
        (row_major, False, True),
        (legacy, False, True),
        (physical, True, True),
        (view, True, True),
        (flat, False, True),
    ):
        assert decode_scale_supported(x, w_scale, m, n, k, False)
        assert decode_scale_supported(x, w_scale, m, n, k, True)
        assert _decode_xscale_transposed(x, m, n, k, False) is plain
        assert _decode_xscale_transposed(x, m, n, k, True) is bpre
    # A strided non-contiguous slice is not a spelling the kernel reads.
    sliced = torch.ones((m, 2 * kb), device="cuda", dtype=torch.float32)[:, :kb]
    assert _decode_xscale_transposed(sliced, m, n, k, False) is None
    assert not decode_scale_supported(sliced, w_scale, m, n, k, True)
    bad_shape = torch.ones((m + 1, kb), device="cuda", dtype=torch.float32)
    assert not decode_scale_supported(bad_shape, w_scale, m, n, k, True)
    # M == K/128 is the one square case.  The two layouts still differ by
    # stride: row-major [8, 8] is (8, 1), the transposed physical buffer
    # viewed as [8, 8] is (1, 8).
    sq = torch.ones((8, 8), device="cuda", dtype=torch.float32)
    sq_physical = sq.t().contiguous()
    assert _decode_xscale_transposed(sq, 8, 2048, 1024, False) is False
    assert _decode_xscale_transposed(sq, 8, 2048, 1024, True) is True
    # A contiguous square is both shapes; the (M, K/128) spelling wins, so
    # the plain op reads it row-major and bpreshuffle reads its legacy
    # column-major bytes.  The explicit stride-(1, M) view spells the other
    # orientation for either op.
    assert _decode_xscale_transposed(sq_physical, 8, 2048, 1024, False) is False
    assert _decode_xscale_transposed(sq_physical, 8, 2048, 1024, True) is True
    assert _decode_xscale_transposed(sq_physical.t(), 8, 2048, 1024, False) is True


def test_blockscale_bpre_decode_not_routed_when_unsupported(monkeypatch):
    assert _decode_dispatch_bpre(monkeypatch, 8, 2048, 7168, decode_ok=False) == "ck"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
