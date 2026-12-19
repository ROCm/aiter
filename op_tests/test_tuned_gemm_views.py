# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Stride contracts of the tuned A16W16 dispatcher and its native providers."""

import importlib

import pytest
import torch

from aiter.ops.opus import _arch

gemm = importlib.import_module("aiter.tuned_gemm")


@pytest.mark.parametrize("provider", ["asm", "opus"])
@pytest.mark.parametrize("strided_input", [None, "activation", "weight"])
def test_mm_preserves_input_strides_and_output_padding(
    monkeypatch, provider, strided_input
):
    m, n, k = 4, 6, 8
    x = torch.arange(m * k * 2, dtype=torch.bfloat16).view(m, -1)
    w = torch.arange(n * k * 2, dtype=torch.bfloat16).view(n, -1)
    x = x[:, ::2] if strided_input == "activation" else x[:, :k]
    w = w[:, ::2] if strided_input == "weight" else w[:, :k]
    storage = torch.full((m, n + 3), -7.0)
    out = storage[:, 1 : 1 + n]
    expected = x.float() @ w.float().T
    launched = []

    def native(a, b, y, *args, **kwargs):
        launched.append(provider)
        assert a.stride(1) == b.stride(1) == 1
        assert y.is_contiguous()
        y.copy_(a.float() @ b.float().T)
        return y

    monkeypatch.setattr(_arch, "_device_arch_and_cu", lambda device: ("gfx942", 80))
    monkeypatch.setattr(
        gemm,
        "get_GEMM_A16W16_config",
        lambda **kwargs: {"libtype": provider, "solidx": 1},
    )
    monkeypatch.setattr(gemm, "gemm_a16w16_asm", native)
    monkeypatch.setattr(gemm, "_opus_launch", native)
    result = gemm.tgemm.mm(x, w, otype=torch.float32, out=out)
    assert result.data_ptr() == out.data_ptr()
    assert result.stride() == out.stride()
    assert torch.equal(out, expected)
    assert torch.all(storage[:, :1] == -7) and torch.all(storage[:, 1 + n :] == -7)
    assert launched == ([provider] if strided_input is None else [])


def test_opus_unavailable_preserves_out(monkeypatch):
    x = torch.ones(3, 4, dtype=torch.bfloat16)
    w = torch.ones(2, 4, dtype=torch.bfloat16)
    out = torch.full((3, 2), -1.0)
    monkeypatch.setattr(gemm, "_opus_launch", None)
    result = gemm.opus_gemm(x, w, 0, otype=torch.float32, out=out)
    assert result.data_ptr() == out.data_ptr()
    assert torch.all(out == 4)


@pytest.mark.parametrize("provider,m", [("asm", 8), ("opus", 352)])
@pytest.mark.parametrize("stride_k", [1, 2])
def test_mi308x_compressor_strided_views(monkeypatch, provider, m, stride_k):
    if not torch.cuda.is_available() or _arch._device_arch_and_cu(
        torch.device("cuda", 0)
    ) != ("gfx942", 80):
        pytest.skip("MI308X compressor config")
    n, k = 1024, 5120
    device = torch.device("cuda", 0)
    generator = torch.Generator(device=device).manual_seed(9450)
    x = torch.randn(m, k, device=device, dtype=torch.bfloat16, generator=generator)
    raw = torch.randn(
        n, k * stride_k, device=device, dtype=torch.bfloat16, generator=generator
    )
    w = raw[:, ::stride_k]
    cfg = (
        {
            "libtype": "asm",
            "solidx": 1,
            "splitK": 5,
            "kernelName": "_ZN5aiter39bf16gemm_fp32bf16_tn_32x64_splitk_cleanE",
        }
        if provider == "asm"
        else {"libtype": "opus", "solidx": 4, "splitK": 3}
    )
    monkeypatch.setattr(gemm, "get_GEMM_A16W16_config", lambda **kwargs: cfg)
    contiguous = gemm.tgemm.mm(x, w.contiguous(), otype=torch.float32)
    storage = torch.full((m, n + 16), 1048576.0, device=device)
    out = storage[:, :n]
    result = gemm.tgemm.mm(x, w, otype=torch.float32, out=out)
    assert result.data_ptr() == out.data_ptr() and result.stride() == (n + 16, 1)
    assert torch.all(storage[:, n:] == 1048576.0)
    ref = x.float() @ w.float().T
    for actual in (contiguous, out):
        assert (actual - ref).norm() / ref.norm() < 1e-4
    torch.testing.assert_close(out, contiguous, atol=0.015, rtol=1e-4)


@pytest.mark.parametrize("provider", ["asm", "opus"])
@pytest.mark.parametrize("gapped", [False, True])
def test_batched_destination_and_stepped_bias(monkeypatch, provider, gapped):
    n, k = 6, 8
    x = torch.ones((2, 4, k), dtype=torch.bfloat16)
    w = torch.ones((n, k), dtype=x.dtype)
    bias = torch.arange(2 * n, dtype=x.dtype)[::2]
    storage = torch.full((2, 5 if gapped else 4, n), -17, dtype=x.dtype)
    out = storage[:, :4]
    expected = x @ w.T + bias

    def native(a, b, y, *args, **kwargs):
        passed = args[0] if provider == "asm" else kwargs["bias"]
        assert passed.is_contiguous()
        y.copy_(a @ b.T + passed)
        return y

    monkeypatch.setattr(_arch, "_device_arch_and_cu", lambda device: ("gfx942", 80))
    monkeypatch.setattr(
        gemm, "get_GEMM_A16W16_config", lambda **kw: {"libtype": provider, "solidx": 1}
    )
    monkeypatch.setattr(gemm, "gemm_a16w16_asm", native)
    monkeypatch.setattr(gemm, "_opus_launch", native)
    result = gemm.tgemm.mm(x, w, bias=bias, out=out)
    assert result is out and torch.equal(result, expected)
    if gapped:
        assert torch.all(storage[:, 4] == -17)


@pytest.mark.parametrize("layout", ["dense", "packed_stepped", "packed_row_padding"])
def test_gfx950_asm_minimax_views(monkeypatch, layout):
    packed = layout != "dense"
    if not torch.cuda.is_available() or _arch._device_arch_and_cu(
        torch.device("cuda", 0)
    ) != ("gfx950", 256):
        pytest.skip("gfx950 ASM configurations")
    from aiter.ops.shuffle import shuffle_weight

    device = torch.device("cuda", 0)
    m, n, k = (48, 4096, 1536) if packed else (256, 1280, 5120)
    generator = torch.Generator(device=device).manual_seed(9588)

    def operand(shape):
        return torch.randint(
            -1, 2, shape, device=device, generator=generator
        ).bfloat16()

    x, w = operand((m, k)), operand((n, k))
    if packed:
        raw = shuffle_weight(w, layout=(16, 16))
        row_padding = layout == "packed_row_padding"
        storage = torch.full(
            (n, k + 16 if row_padding else k * 2), -17, device=device, dtype=w.dtype
        )
        weight = storage[:, :k] if row_padding else storage[:, ::2]
        weight.copy_(raw)
        weight.is_shuffled = True
        bias = None
    else:
        weight = w
        bias = operand((2 * n,))[::2]
    expected = x.float() @ w.float().T
    if bias is not None:
        expected += bias.float()
    cfg = {
        "libtype": "asm",
        "solidx": 0 if packed else 8,
        "splitK": 1 if packed else 4,
        "kernelName": (
            "_ZN5aiter42bf16gemm_fp32bf16_tn_32x64_bshuffle_splitkE"
            if packed
            else "_ZN5aiter39bf16gemm_fp32bf16_tn_96x64_splitk_cleanE"
        ),
    }

    def select(**kwargs):
        assert kwargs["bpreshuffle"] == packed
        return cfg

    monkeypatch.setattr(gemm, "get_GEMM_A16W16_config", select)
    backing = torch.full((2, m // 2 + 1, n), -768, device=device, dtype=w.dtype)
    out = backing[:, : m // 2]
    result = gemm.tgemm.mm(x.view(2, m // 2, k), weight, bias=bias, out=out)
    assert result is out
    torch.testing.assert_close(out.reshape(m, n), expected.bfloat16(), rtol=0, atol=0)
    assert torch.all(backing[:, -1] == -768)
    if packed:
        assert torch.all((storage[:, k:] if row_padding else storage[:, 1::2]) == -17)


@pytest.mark.parametrize("row_padding", [False, True])
def test_asm_keeps_shuffled_weight_bytes_in_order(monkeypatch, row_padding):
    from aiter.ops.shuffle import shuffle_weight

    n, k = 32, 32
    w = torch.arange(n * k).float().remainder(11).to(torch.bfloat16).view(n, k)
    packed = shuffle_weight(w, layout=(16, 16))
    storage = torch.full((n, k + 16 if row_padding else k * 2), -17, dtype=w.dtype)
    stepped = storage[:, :k] if row_padding else storage[:, ::2]
    stepped.copy_(packed)
    stepped.is_shuffled = True
    x = torch.ones(2, k, dtype=w.dtype)
    calls = []

    def native(a, b, y, bias, split_k, name, shuffled):
        assert shuffled and a.is_contiguous() and b.is_contiguous()
        assert torch.equal(b, packed)
        calls.append(shuffled)
        y.copy_(a.float() @ w.float().T)
        return y

    monkeypatch.setattr(_arch, "_device_arch_and_cu", lambda device: ("gfx950", 256))
    monkeypatch.setattr(
        gemm, "get_GEMM_A16W16_config", lambda **kw: {"libtype": "asm", "solidx": 0}
    )
    monkeypatch.setattr(gemm, "gemm_a16w16_asm", native)
    result = gemm.tgemm.mm(x, stepped, otype=torch.float32)
    assert calls == [True] and torch.equal(result, x.float() @ w.float().T)
    assert torch.all((storage[:, k:] if row_padding else storage[:, 1::2]) == -17)


@pytest.mark.parametrize("destination", ["allocated", "flat", "batched"])
def test_gapped_activation_preserves_fp32_accumulator(monkeypatch, destination):
    # 257 is exact in FP32. Rounding the GEMM to BF16 first gives 256.
    x = torch.ones((2, 3, 2), dtype=torch.bfloat16)[:, :2]
    w = torch.tensor([[256, -99, 1, -99], [256, -99, 1, -99]], dtype=x.dtype)[:, ::2]
    bias = torch.arange(4, dtype=x.dtype)[::2]
    expected = x.float() @ w.float().T + bias.float()
    storage = torch.full((2, 3, 3), -17.0)
    out = None
    if destination == "flat":
        out = storage.view(6, 3)[:4, :2]
    elif destination == "batched":
        out = storage[:, :2, :2]
    monkeypatch.setattr(
        gemm, "get_GEMM_A16W16_config", lambda **kw: pytest.fail("unexpected dispatch")
    )
    monkeypatch.setattr(_arch, "_device_arch_and_cu", lambda device: ("gfx1250", 96))
    actual = gemm.tgemm.mm(x, w, bias=bias, otype=torch.float32, out=out)
    torch.testing.assert_close(actual.view_as(expected), expected, rtol=0, atol=0)
    if out is not None:
        assert out.data_ptr() == actual.data_ptr()
        assert torch.count_nonzero(storage != -17) == expected.numel()


def test_skinny_honors_padded_destination_and_weight(monkeypatch):
    import aiter

    m, n, k = 4, 64, 128
    x = torch.arange(m * k).remainder(7).bfloat16().view(2, 2, k)
    w = torch.arange(n * (k + 8)).view(n, k + 8).remainder(5).bfloat16()[:, :k]
    storage = torch.full((m, n + 1), -17, dtype=x.dtype)
    out = storage[:, :n]
    monkeypatch.setattr(_arch, "_device_arch_and_cu", lambda device: ("gfx942", 80))
    monkeypatch.setattr(gemm, "get_cu_num", lambda: 80)
    monkeypatch.setattr(
        gemm, "get_GEMM_A16W16_config", lambda **kw: {"libtype": "skinny", "solidx": 2}
    )

    def native(weights, inp, dest, rows, cu):
        # The native binding forwards only data pointers and dimensions.
        weights = weights.as_strided((n, k), (k, 1))
        dest.as_strided((m, n), (n, 1)).copy_(inp @ weights.T)

    monkeypatch.setattr(aiter, "wv_splitk_small_fp16_bf16", native)
    actual = gemm.tgemm.mm(x, w, out=out)
    assert actual is out
    torch.testing.assert_close(out, x.reshape(m, k) @ w.T, rtol=0, atol=0)
    assert torch.all(storage[:, n] == -17)


def test_rejects_weight_with_different_logical_k(monkeypatch):
    x = torch.zeros((2, 3, 32), dtype=torch.bfloat16)[:, :2]
    w = torch.zeros((64, 32), dtype=x.dtype)[:, :16]
    monkeypatch.setattr(
        _arch, "_device_arch_and_cu", lambda device: pytest.fail("unexpected dispatch")
    )
    with pytest.raises(ValueError, match="weight"):
        gemm.tgemm.mm(x, w)


@pytest.mark.parametrize("native", [False, True])
def test_flydsl_gfx950_padded_fp32_output(monkeypatch, native):
    if native and (
        not torch.cuda.is_available()
        or _arch._device_arch_and_cu(torch.device("cuda", 0)) != ("gfx950", 256)
    ):
        pytest.skip("gfx950 FlyDSL configuration")
    if not native:
        monkeypatch.setattr(
            _arch, "_device_arch_and_cu", lambda device: ("gfx950", 256)
        )

        def launch(a, b, *, out, **kw):
            assert out is None or out.is_contiguous()
            return torch.mm(a.float(), b.float().T, out=out)

        monkeypatch.setattr(gemm._get_flydsl_gemm_kernels(), "flydsl_hgemm", launch)
    device = "cuda" if native else "cpu"
    n, k = (6144, 2048) if native else (16, 32)
    x = torch.ones((2, 2, k), device=device, dtype=torch.bfloat16)
    w = torch.ones((n, k), device=device, dtype=x.dtype)
    cfg = {
        "libtype": "flydsl",
        "solidx": 91,
        "kernelName": "flydsl_hgemm_abf16_wbf16_fp32_t16x16x128x6_ks1_w1x1x1_bias0_ktail0_gm4_pft_gfx950",
    }
    monkeypatch.setattr(gemm, "get_GEMM_A16W16_config", lambda **kw: cfg)
    store = torch.full((4, n + 1), -17.0, device=device)
    out = store[:, :n]
    assert gemm.tgemm.mm(x, w, otype=torch.float32, out=out) is out
    assert torch.all(out == k) and torch.all(store[:, n] == -17)


@pytest.mark.parametrize("offset", [0, 1])
def test_flydsl_ring_output_alignment(monkeypatch, offset):
    x = torch.ones(8, 32, dtype=torch.bfloat16)
    w = torch.ones(16, 32, dtype=x.dtype)
    w.is_shuffled = True
    storage = torch.full((x.size(0) * w.size(0) + 1,), -17, dtype=x.dtype)
    out = storage[offset : offset + x.size(0) * w.size(0)].view(8, 16)
    cfg = {
        "libtype": "flydsl",
        "solidx": 11,
        "kernelName": "flydsl_hgemm_abf16_wbf16_bf16_t32x16x64x3_ks1_w1x4x1_bias0_ktail0_gm0_prg_gfx950",
    }
    calls = []

    def launch(a, b, *, out, policy, bpreshuffle, **kw):
        assert policy == "rg" and bpreshuffle
        assert out is None or out.data_ptr() % 16 == 0
        calls.append(out is None)
        return torch.full((8, 16), 31, dtype=a.dtype) if out is None else out.fill_(31)

    monkeypatch.setattr(_arch, "_device_arch_and_cu", lambda device: ("gfx950", 256))
    monkeypatch.setattr(gemm, "get_GEMM_A16W16_config", lambda **kw: cfg)
    monkeypatch.setattr(gemm._get_flydsl_gemm_kernels(), "flydsl_hgemm", launch)
    result = gemm.tgemm.mm(x, w, out=out)
    assert calls == [bool(offset)] and result is out
    assert torch.all(out == 31) and storage[0 if offset else -1] == -17
