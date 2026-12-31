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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


@pytest.mark.parametrize("m, blocks", [(2000, [768, 768, 464]), (768, [768])])
def test_gemm_a8w8_blockscale_cktile_runs_large_tensors_by_rows(monkeypatch, m, blocks):
    calls = []

    def fake_cktile(XQ, WQ, x_scale, w_scale, Y, **kwargs):
        assert XQ.shape[0] == x_scale.shape[0] == Y.shape[0]
        assert kwargs == {"splitK": 2, "kernelName": "tuned_kernel"}
        calls.append(XQ.shape[0])
        Y.copy_(XQ[:, :1].float() * x_scale[:, :1])
        return Y

    monkeypatch.setattr(gemm_mod, "gemm_a8w8_blockscale_cktile", fake_cktile)
    monkeypatch.setattr(gemm_mod, "_cktile_row_block", lambda row_bytes: 768)
    monkeypatch.setattr(
        gemm_mod,
        "get_CKGEMM_config",
        lambda *a, **kw: {**SPLIT_K_CONFIG, "libtype": "cktile"},
    )
    xq = torch.ones((m, K), device="cuda", dtype=dtypes.fp8)
    wq = torch.ones((N, K), device="cuda", dtype=dtypes.fp8)
    x_scale = torch.arange(m, device="cuda", dtype=torch.float32)[:, None]
    x_scale = x_scale.repeat(1, K // BLOCK)
    w_scale = torch.ones((N // BLOCK, K // BLOCK), device="cuda", dtype=torch.float32)
    out = gemm_mod.gemm_a8w8_blockscale(xq, wq, x_scale, w_scale)
    assert calls == blocks
    assert torch.equal(out, x_scale[:, :1].to(out.dtype).expand(m, N))


@pytest.mark.parametrize("row_bytes", [7168, 16384, 18432, 73728, 1 << 22])
def test_cktile_row_block_stays_below_2gib(row_bytes):
    rows = gemm_mod._cktile_row_block(row_bytes)
    assert 0 < rows * row_bytes < 1 << 31
    assert rows % 768 == 0 or rows < 768
