# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import inspect
import re

import pytest
import torch

import aiter.ops.triton.conv.block_local_dynamic_conv1d as dynamic_conv
from aiter.ops.triton.conv.block_local_dynamic_conv1d import (
    block_local_dynamic_conv1d,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.conv_config_utils import get_conv_config

requires_gfx950 = pytest.mark.skipif(
    not torch.cuda.is_available() or arch_info.get_arch() != "gfx950",
    reason="block-local dynamic convolution requires gfx950",
)
pytestmark = requires_gfx950


def _reference(x, delta, base, block_size, group_size):
    rows, channels = x.shape
    output = torch.empty((rows, channels), dtype=x.dtype, device="cuda")
    for row in range(rows):
        groups = torch.arange(channels, device="cuda") // group_size
        value = (base[0].float() + delta[row, 0, groups].float()) * x[row].float()
        if row % block_size:
            value += (base[1].float() + delta[row, 1, groups].float()) * x[
                row - 1
            ].float()
        output[row] = value
    return output


def generate_block_local_dynamic_conv1d_inputs(
    rows, channels, block_size, group_size, dtype
):
    torch.manual_seed(0)
    x = torch.randn((rows, channels), dtype=dtype, device="cuda")
    delta = torch.randn((rows, 2, channels // group_size), dtype=dtype, device="cuda")
    base = torch.randn((2, channels), dtype=dtype, device="cuda")
    return x, delta, base


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "rows, channels, block_size, group_size",
    [(8, 37, 8, 1), (24, 96, 8, 16), (16, 5120, 8, 16)],
)
def test_block_local_dynamic_conv1d_matches_reference(
    dtype, rows, channels, block_size, group_size
):
    x, delta, base = generate_block_local_dynamic_conv1d_inputs(
        rows, channels, block_size, group_size, dtype
    )
    actual = block_local_dynamic_conv1d(
        x, delta, base, block_size=block_size, group_size=group_size
    )
    expected = _reference(x, delta, base, block_size, group_size)

    assert actual.shape == x.shape
    assert actual.dtype == x.dtype
    assert actual.device == x.device
    torch.testing.assert_close(actual, expected)


def test_block_local_dynamic_conv1d_has_no_cross_block_leakage():
    dtype = torch.float16
    block_size = 4
    group_size = 2
    x = torch.ones((8, 8), dtype=dtype, device="cuda")
    x[3] = 1000
    delta = torch.zeros((8, 2, 4), dtype=dtype, device="cuda")
    base = torch.zeros((2, 8), dtype=dtype, device="cuda")
    base[1] = 1

    actual = block_local_dynamic_conv1d(
        x, delta, base, block_size=block_size, group_size=group_size
    )

    assert torch.count_nonzero(actual[0]) == 0
    assert torch.count_nonzero(actual[4]) == 0
    torch.testing.assert_close(actual[3], torch.ones_like(actual[3]))
    torch.testing.assert_close(actual[5], torch.ones_like(actual[5]))


@pytest.mark.parametrize("source", ["base", "delta"])
def test_block_local_dynamic_conv1d_uses_each_coefficient_source(source):
    dtype = torch.bfloat16
    x = torch.arange(1, 17, dtype=dtype, device="cuda").reshape(4, 4)
    delta = torch.zeros((4, 2, 2), dtype=dtype, device="cuda")
    base = torch.zeros((2, 4), dtype=dtype, device="cuda")
    if source == "base":
        base[0] = 2
        base[1] = 3
    else:
        delta[:, 0] = 2
        delta[:, 1] = 3

    actual = block_local_dynamic_conv1d(x, delta, base, block_size=2, group_size=2)
    expected = _reference(x, delta, base, block_size=2, group_size=2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_block_local_dynamic_conv1d_does_not_mutate_inputs(dtype):
    x, delta, base = generate_block_local_dynamic_conv1d_inputs(16, 64, 8, 16, dtype)
    snapshots = [tensor.clone() for tensor in (x, delta, base)]

    block_local_dynamic_conv1d(x, delta, base, 8, 16)

    for tensor, snapshot in zip((x, delta, base), snapshots):
        assert torch.equal(tensor.view(torch.int16), snapshot.view(torch.int16))


def test_block_local_dynamic_conv1d_tap_order_and_boundaries():
    dtype = torch.float16
    x = torch.tensor([[1.0], [2.0], [4.0], [8.0]], dtype=dtype, device="cuda")
    delta = torch.zeros((4, 2, 1), dtype=dtype, device="cuda")
    base = torch.tensor([[10.0], [1.0]], dtype=dtype, device="cuda")

    actual = block_local_dynamic_conv1d(x, delta, base, 2, 1)
    expected = torch.tensor(
        [[10.0], [21.0], [40.0], [84.0]], dtype=dtype, device="cuda"
    )

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "dtype, previous, current, tap0, tap1, atol",
    [
        (torch.float16, -12.734375, 9.796875, -7.78125, -6.2734375, 0.005),
        (torch.bfloat16, -12.75, 9.8125, -7.78125, -6.28125, 0.05),
    ],
)
def test_block_local_dynamic_conv1d_uses_fp32_accumulation(
    dtype, previous, current, tap0, tap1, atol
):
    x = torch.tensor([[previous], [current]], dtype=dtype, device="cuda")
    delta = torch.zeros((2, 2, 1), dtype=dtype, device="cuda")
    base = torch.tensor([[tap0], [tap1]], dtype=dtype, device="cuda")

    actual = block_local_dynamic_conv1d(x, delta, base, 2, 1)[1, 0].float()
    fp32_reference = (
        base[0, 0].float() * x[1, 0].float() + base[1, 0].float() * x[0, 0].float()
    )
    low_precision = base[0, 0] * x[1, 0] + base[1, 0] * x[0, 0]

    assert torch.abs(low_precision.float() - fp32_reference) > 4 * atol
    torch.testing.assert_close(actual, fp32_reference, rtol=0, atol=atol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_block_local_dynamic_conv1d_accepts_required_views(dtype):
    rows, channels = 16, 64
    x_storage = torch.randn((rows, channels + 7), dtype=dtype, device="cuda")
    x = x_storage[:, :channels]
    delta_storage = torch.randn((rows, 4, 8), dtype=dtype, device="cuda")
    delta = delta_storage[:, ::2, :]
    base = torch.randn((2, channels), dtype=dtype, device="cuda")

    assert x.stride() == (channels + 7, 1)
    assert delta.stride(1) > delta.shape[2]
    actual = block_local_dynamic_conv1d(x, delta, base, block_size=8, group_size=8)
    expected = _reference(x, delta, base, block_size=8, group_size=8)
    torch.testing.assert_close(actual, expected)


def test_block_local_dynamic_conv1d_accepts_padded_delta_taps():
    dtype = torch.float16
    rows, channels, groups = 8, 32, 4
    x = torch.randn((rows, channels), dtype=dtype, device="cuda")
    delta_storage = torch.randn((80,), dtype=dtype, device="cuda")
    delta = delta_storage.as_strided((rows, 2, groups), (10, 6, 1))
    base = torch.randn((2, channels), dtype=dtype, device="cuda")

    assert delta.stride(0) == delta.stride(1) + groups
    assert delta.stride(0) < 2 * delta.stride(1)
    actual = block_local_dynamic_conv1d(x, delta, base, 8, 8)
    expected = _reference(x, delta, base, 8, 8)
    torch.testing.assert_close(actual, expected)


def test_block_local_dynamic_conv1d_rejects_overlapping_delta_rows():
    dtype = torch.float16
    rows, channels, groups = 8, 32, 4
    x = torch.randn((rows, channels), dtype=dtype, device="cuda")
    delta_storage = torch.randn((73,), dtype=dtype, device="cuda")
    delta = delta_storage.as_strided((rows, 2, groups), (9, 6, 1))
    base = torch.randn((2, channels), dtype=dtype, device="cuda")

    assert delta.stride(0) < delta.stride(1) + groups
    with pytest.raises(ValueError, match="nonoverlapping"):
        block_local_dynamic_conv1d(x, delta, base, 8, 8)


def test_block_local_dynamic_conv1d_empty_rows():
    dtype = torch.float16
    x = torch.empty((0, 32), dtype=dtype, device="cuda")
    delta = torch.empty((0, 2, 2), dtype=dtype, device="cuda")
    base = torch.randn((2, 32), dtype=dtype, device="cuda")

    output = block_local_dynamic_conv1d(x, delta, base, block_size=8, group_size=16)

    assert output.shape == x.shape
    assert output.dtype == x.dtype
    assert output.device == x.device


def test_block_local_dynamic_conv1d_empty_channels():
    dtype = torch.bfloat16
    x = torch.empty((8, 0), dtype=dtype, device="cuda")
    delta = torch.empty((8, 2, 0), dtype=dtype, device="cuda")
    base = torch.empty((2, 0), dtype=dtype, device="cuda")

    output = block_local_dynamic_conv1d(x, delta, base, block_size=8, group_size=16)

    assert output.shape == x.shape
    assert output.dtype == x.dtype
    assert output.device == x.device
    assert output.is_contiguous()
    wrapper_source = inspect.getsource(block_local_dynamic_conv1d.__wrapped__)
    assert "if output.numel() == 0" in wrapper_source


def test_block_local_dynamic_conv1d_uses_int64_address_indices():
    source = inspect.getsource(dynamic_conv._block_local_dynamic_conv1d_kernel.fn)
    assert "row = tl.program_id(0).to(tl.int64)" in source
    assert "tl.program_id(1).to(tl.int64)" in source
    assert re.search(r"tl\.arange\(\s*0,\s*BLOCK_SIZE\s*\)\.to\(tl\.int64\)", source)


def test_block_local_dynamic_conv1d_gfx950_config_is_a_fresh_copy():
    config = get_conv_config("BLOCK-LOCAL-DYNAMIC-CONV1D")
    original = config.copy()
    assert set(config) == {"BLOCK_SIZE", "num_warps"}

    config.clear()
    assert get_conv_config("BLOCK-LOCAL-DYNAMIC-CONV1D") == original


def test_block_local_dynamic_conv1d_rejects_unsupported_arch(monkeypatch):
    x, delta, base = _valid_inputs()
    monkeypatch.setattr(dynamic_conv, "get_arch", lambda: "gfx942", raising=False)

    with pytest.raises(ValueError, match="supports gfx950"):
        block_local_dynamic_conv1d(x, delta, base, 8, 16)


def test_block_local_dynamic_conv1d_torch_compile():
    x, delta, base = generate_block_local_dynamic_conv1d_inputs(
        16, 64, 8, 16, torch.bfloat16
    )

    compiled = torch.compile(block_local_dynamic_conv1d, fullgraph=True)
    actual = compiled(x, delta, base, 8, 16)
    expected = _reference(x, delta, base, 8, 16)
    torch.testing.assert_close(actual, expected)


def test_block_local_dynamic_conv1d_graph_replay():
    x, delta, base = generate_block_local_dynamic_conv1d_inputs(
        16, 64, 8, 16, torch.float16
    )
    block_local_dynamic_conv1d(x, delta, base, 8, 16)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = block_local_dynamic_conv1d(x, delta, base, 8, 16)

    x.copy_(torch.randn_like(x))
    delta.copy_(torch.randn_like(delta))
    base.copy_(torch.randn_like(base))
    graph.replay()
    torch.cuda.synchronize()

    expected = _reference(x, delta, base, 8, 16)
    torch.testing.assert_close(actual, expected)


def _valid_inputs():
    return generate_block_local_dynamic_conv1d_inputs(8, 32, 8, 16, torch.float16)


@pytest.mark.parametrize(
    "change, match",
    [
        (lambda x, delta, base: (x.reshape(2, 4, 32), delta, base), "x must be 2D"),
        (lambda x, delta, base: (x, delta[:, :1], base), "delta shape"),
        (lambda x, delta, base: (x, delta, base[:1]), "base shape"),
        (
            lambda x, delta, base: (x.float(), delta, base),
            "float16 or bfloat16",
        ),
        (
            lambda x, delta, base: (x, delta.to(torch.bfloat16), base),
            "same dtype",
        ),
        (
            lambda x, delta, base: (
                torch.empty((8, 64), dtype=x.dtype, device="cuda")[:, ::2],
                delta,
                base,
            ),
            "channel-contiguous",
        ),
        (
            lambda x, delta, base: (x, delta.transpose(1, 2), base),
            "group-contiguous",
        ),
        (
            lambda x, delta, base: (
                x,
                delta,
                torch.empty((2, 64), dtype=x.dtype, device="cuda")[:, ::2],
            ),
            "base must be contiguous",
        ),
    ],
)
def test_block_local_dynamic_conv1d_rejects_invalid_tensors(change, match):
    x, delta, base = change(*_valid_inputs())
    with pytest.raises(ValueError, match=match):
        block_local_dynamic_conv1d(x, delta, base, 8, 16)


@pytest.mark.parametrize(
    "block_size, group_size, match",
    [
        (0, 16, "block_size must be positive"),
        (8, 0, "group_size must be positive"),
        (3, 16, "rows.*divisible"),
        (8, 3, "channels.*divisible"),
    ],
)
def test_block_local_dynamic_conv1d_rejects_invalid_sizes(
    block_size, group_size, match
):
    x, delta, base = _valid_inputs()
    with pytest.raises(ValueError, match=match):
        block_local_dynamic_conv1d(x, delta, base, block_size, group_size)


def test_block_local_dynamic_conv1d_rejects_device_mismatch():
    x, delta, _ = _valid_inputs()
    base_cpu = torch.empty((2, 32), dtype=torch.float16, device="cpu")
    with pytest.raises(ValueError, match="same device"):
        block_local_dynamic_conv1d(x, delta, base_cpu, 8, 16)


def test_block_local_dynamic_conv1d_rejects_cpu_input():
    x = torch.empty((8, 32), dtype=torch.float16, device="cpu")
    delta = torch.empty((8, 2, 2), dtype=torch.float16, device="cpu")
    base = torch.empty((2, 32), dtype=torch.float16, device="cpu")
    with pytest.raises(ValueError, match="ROCm accelerator"):
        block_local_dynamic_conv1d(x, delta, base, 8, 16)
