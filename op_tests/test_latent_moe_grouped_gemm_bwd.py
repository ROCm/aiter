# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from itertools import pairwise

import pytest
import torch


def _inputs(counts, k, n, device="cpu"):
    gen = torch.Generator(device=device).manual_seed(35)

    def rand(*shape):
        return torch.randn(*shape, device=device, generator=gen).to(torch.bfloat16)

    rows = sum(counts)
    offsets = torch.tensor([0, *counts], device=device).cumsum(0, dtype=torch.int32)
    return rand(rows, k), rand(len(counts), n, k), rand(rows, n), offsets


def _reference(x, weight, dy, offsets):
    """FP32 dgrad and wgrad, one independent GEMM per expert."""
    dx = torch.empty_like(x, dtype=torch.float32)
    dw = torch.zeros_like(weight, dtype=torch.float32)
    bounds = offsets.tolist()
    for e, (start, end) in enumerate(pairwise(bounds)):
        if start != end:
            grad = dy[start:end].float()
            dx[start:end] = grad @ weight[e].float()
            dw[e] = grad.T @ x[start:end].float()
    return dx, dw


@pytest.mark.parametrize("counts", [(0, 1, 5, 0, 2), (0, 0)])
@pytest.mark.parametrize("k,n", [(7, 3), (3, 7)])
def test_reference_against_autograd(counts, k, n):
    x, weight, dy, offsets = _inputs(counts, k, n)
    dx, dw = _reference(x, weight, dy, offsets)
    ids = torch.arange(len(counts)).repeat_interleave(torch.tensor(counts))
    xf = x.float().requires_grad_()
    wf = weight.float().requires_grad_()
    y = torch.bmm(wf[ids], xf.unsqueeze(-1)).squeeze(-1)
    ref_dx, ref_dw = torch.autograd.grad(y, (xf, wf), dy.float())
    torch.testing.assert_close(dx, ref_dx)
    torch.testing.assert_close(dw, ref_dw)


def test_input_contract():
    from aiter.ops.opus.latent_moe_grouped_gemm_bwd import latent_moe_grouped_gemm_bwd

    x, w, dy, offsets = _inputs((2, 0, 1), 7, 3)
    with pytest.raises(TypeError, match="int32"):
        latent_moe_grouped_gemm_bwd(x, w, dy, offsets.long())
    with pytest.raises(ValueError, match="E[+]1"):
        latent_moe_grouped_gemm_bwd(x, w, dy, offsets[:-1])
    with pytest.raises(ValueError, match="agree"):
        latent_moe_grouped_gemm_bwd(x, w, dy[:-1], offsets)


def _require_gfx950():
    if not torch.version.hip or not torch.cuda.is_available():
        pytest.skip("requires gfx950")
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx950":
        pytest.skip("requires gfx950")


@pytest.mark.parametrize("k,n", [(3584, 3072), (3072, 3584)])
def test_gfx950_projection(k, n):
    _require_gfx950()
    from aiter.ops.opus.latent_moe_grouped_gemm_bwd import latent_moe_grouped_gemm_bwd

    args = _inputs((1, 0, 17), k, n, device="cuda:0")
    dx, dw = latent_moe_grouped_gemm_bwd(*args)
    ref_dx, ref_dw = _reference(*args)
    torch.testing.assert_close(dx, ref_dx.bfloat16(), atol=0.03125, rtol=0.015625)
    torch.testing.assert_close(dw, ref_dw, atol=1e-4, rtol=1e-4)


def test_gfx950_empty_and_unaligned_on_current_stream():
    _require_gfx950()
    from aiter.ops.opus.latent_moe_grouped_gemm_bwd import latent_moe_grouped_gemm_bwd

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x, w, dy, off = _inputs((0, 3), 7, 5, device="cuda:0")
        storage = x.new_empty(x.numel() + 1)
        x = storage[1:].view_as(x).copy_(x)
        for ends in ((0, 0, 3), (0, 3, 3)):
            off.copy_(torch.tensor(ends, device=off.device, dtype=off.dtype))
            dx, dw = latent_moe_grouped_gemm_bwd(x, w, dy, off)
            ref_dx, ref_dw = _reference(x, w, dy, off)
            torch.testing.assert_close(dx, ref_dx.bfloat16())
            torch.testing.assert_close(dw, ref_dw)
        dx, dw = latent_moe_grouped_gemm_bwd(x[:0], w, dy[:0], off.zero_())
        assert dx.shape == (0, 7)
        assert torch.count_nonzero(dw).item() == 0


def test_offset_range():
    from aiter.ops.opus.latent_moe_grouped_gemm_bwd import latent_moe_grouped_gemm_bwd

    x = torch.empty((2**31, 1), device="meta", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="final int32 expert offset"):
        latent_moe_grouped_gemm_bwd(
            x, x.new_empty((1, 1, 1)), x, x.new_empty(2, dtype=torch.int32)
        )


@pytest.mark.parametrize("k,n", [(3584, 3072), (3072, 3584)])
def test_windowed_kimi_replay(monkeypatch, k, n):
    _require_gfx950()
    from aiter.ops.opus import _latent_moe_bwd_gfx950 as backend
    from aiter.ops.opus.latent_moe_grouped_gemm_bwd import latent_moe_grouped_gemm_bwd

    # Exercise several boundaries with dense random data in a small CI case.
    monkeypatch.setattr(backend, "_KIMI_WINDOW_ROWS", 8)
    args = _inputs((2, 22, 0, 0, 3), k, n, "cuda:0")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        latent_moe_grouped_gemm_bwd(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            dx, dw = latent_moe_grouped_gemm_bwd(*args)
        for ends in (
            (0, 2, 24, 24, 24, 27),
            (0, 8, 8, 8, 25, 27),
            (0, 0, 8, 16, 27, 27),
        ):
            args[3].copy_(torch.tensor(ends, device=args[3].device, dtype=torch.int32))
            dw.fill_(float("nan"))
            graph.replay()
            ref_dx, ref_dw = _reference(*args)
            torch.testing.assert_close(
                dx, ref_dx.bfloat16(), atol=0.03125, rtol=0.015625
            )
            torch.testing.assert_close(dw, ref_dw, atol=1e-4, rtol=1e-4)


@pytest.fixture
def launched_symbols(monkeypatch):
    _require_gfx950()
    from aiter.ops.opus import _latent_moe_bwd_gfx950 as backend

    symbols = []
    get_function = backend.get_function

    def record(path, symbol, device):
        symbols.append(symbol)
        return get_function(path, symbol, device)

    monkeypatch.setattr(backend, "get_function", record)
    return symbols


@pytest.mark.parametrize("e,r,k,n", [(1025, 1, 3072, 3584), (1, 599169, 3584, 3072)])
def test_kimi_dispatch_boundaries(launched_symbols, e, r, k, n):
    from aiter.ops.opus import _latent_moe_bwd_gfx950 as backend
    from aiter.ops.opus.latent_moe_grouped_gemm_bwd import latent_moe_grouped_gemm_bwd

    if torch.cuda.mem_get_info()[0] < e * n * k * 6 + r * (2 * k + n) * 2 + 2**30:
        pytest.skip("insufficient free memory for the full-sized boundary")
    x = torch.zeros((r, k), device="cuda:0", dtype=torch.bfloat16)
    w = x.new_zeros((e, n, k))
    dy = x.new_zeros((r, n))
    offsets = x.new_zeros(e + 1, dtype=torch.int32)
    offsets[-1] = r
    x[:, 0], dy[:, 0], w[-1, 0, 0] = 1, 1, 2
    x[-1, -1], dy[-1, -1] = 2, 3
    dx, dw = latent_moe_grouped_gemm_bwd(x, w, dy, offsets)
    sequence = [backend._PLAN, backend._TN + "_stream", backend._NN + "_compact"]
    assert launched_symbols == sequence * (1 if e > 1 else 2)
    assert (dx[:, 0] == 2).all().item()
    assert dw[-1, 0, 0].item() == r
    assert dw[-1, 0, -1].item() == 2 and dw[-1, -1, 0].item() == 3
    assert dw[-1, -1, -1].item() == 6


@pytest.mark.parametrize("misaligned_operand", [None, 0, 1, 2])
def test_scalar_dispatch(launched_symbols, misaligned_operand):
    from aiter.ops.opus import _latent_moe_bwd_gfx950 as backend
    from aiter.ops.opus.latent_moe_grouped_gemm_bwd import latent_moe_grouped_gemm_bwd

    k, n = (7, 5) if misaligned_operand is None else (3584, 3072)
    args = list(_inputs((2,), k, n, "cuda:0"))
    if misaligned_operand is not None:
        t = args[misaligned_operand]
        args[misaligned_operand] = t.new_empty(t.numel() + 1)[1:].view_as(t).copy_(t)
    dx, dw = latent_moe_grouped_gemm_bwd(*args)
    assert launched_symbols == [backend._GENERIC + "nn", backend._GENERIC + "tn_f32"]
    ref_dx, ref_dw = _reference(*args)
    torch.testing.assert_close(dx, ref_dx.bfloat16(), atol=0.03125, rtol=0.015625)
    torch.testing.assert_close(dw, ref_dw, atol=1e-4, rtol=1e-4)
