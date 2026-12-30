# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.quant import quant_fp8_per_tensor_segment as segment_quant
from aiter.ops.triton.quant.quant_fp8_per_tensor_segment import (
    quant_fp8_per_tensor_segment_m,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils._triton.arch_info import get_arch

pytestmark = pytest.mark.skipif(
    get_arch() != "gfx950", reason="the config is gfx950-only"
)

FP8 = [torch.float8_e4m3fn, torch.float8_e5m2]
DTYPES = [torch.bfloat16, torch.float32]
# Rows of each segment, and columns.
CASES = [
    ([7], 768),
    ([0, 1024, 0, 513, 64], 2048),
    ([0, 0, 5, 900, 1, 2, 3, 4] * 4, 100),
    # One segment has more tiles than the scale kernel reads at a time.
    ([3, 9000, 0, 1, 64, 0], 256),
    ([0, 0], 768),
]
# Largest values of the segments: very different scales, and a segment of zeros.
MAGNITUDES = [1e-3, 1.0, 37.0, 0.0, 3e4, 1e-6]


def make_indptrs(seg_rows, block_size=32, device="cuda"):
    """seg_indptr and tile_seg_indptr of quant_fp8_per_tensor_segment_m."""
    rows = torch.tensor([0, *seg_rows], device=device)
    tiles = (rows + block_size - 1) // block_size
    return rows.cumsum(0).int(), tiles.cumsum(0).int()


def _input(seg_rows, K, dtype):
    torch.manual_seed(0)
    parts = [
        torch.randn((m, K), dtype=torch.float32, device="cuda")
        * MAGNITUDES[i % len(MAGNITUDES)]
        for i, m in enumerate(seg_rows)
    ]
    return torch.cat(parts).to(dtype)


def _reference(x, quant_dtype, epsilon=0.0, pow_2=False):
    """x_fp8, amax, scale and 1 / scale of one segment in torch."""
    x = x.float()
    fp8_max = torch.finfo(quant_dtype).max
    # amax ignores NaN.
    values = x[~x.isnan()].abs()
    amax = values.max() if values.numel() else x.new_zeros(())
    a = amax.clamp(min=epsilon).double()
    scale = torch.ones_like(amax)
    if 0 < a < float("inf"):
        # FP64 and then FP32 gives the correctly rounded quotient.
        scale = (fp8_max / a).float().clamp(max=torch.finfo(torch.float32).max)
        if pow_2:
            scale = (2 ** scale.double().log2().floor()).float()
    v = x * scale
    # The kernel saturates only finite values.
    v = torch.where(v.isinf(), v, v.clamp(-fp8_max, fp8_max))
    return v.to(quant_dtype), amax, scale, (1 / scale.double()).float()


def _check(x, seg_rows, quant_dtype, transpose=True, block_size=32, **options):
    out = quant_fp8_per_tensor_segment_m(
        x,
        *make_indptrs(seg_rows, block_size, x.device),
        block_size=block_size,
        quant_dtype=quant_dtype,
        transpose=transpose,
        epsilon=options.get("epsilon", 0.0),
        force_pow_2_scales=options.get("pow_2", False),
    )
    x_fp8, x_fp8_t, *stats = out
    K = x.shape[1]
    assert x_fp8.shape == x.shape and x_fp8.dtype == quant_dtype
    assert (x_fp8_t is not None) == transpose
    start = 0
    for s, m in enumerate(seg_rows):
        end = start + m
        ref, *ref_stats = _reference(x[start:end], quant_dtype, **options)
        pairs = [(x_fp8[start:end].float(), ref.float())]
        if transpose:
            seg_t = x_fp8_t[K * start : K * end].view(K, m)
            pairs.append((seg_t.float(), ref.float().T))
        pairs += [(value[s], expected) for value, expected in zip(stats, ref_stats)]
        for value, expected in pairs:
            torch.testing.assert_close(
                value,
                expected,
                rtol=0,
                atol=0,
                equal_nan=True,
                msg=lambda text, s=s: f"segment {s}: {text}",
            )
        start = end


@pytest.mark.parametrize("seg_rows, K", CASES)
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("quant_dtype", FP8)
@pytest.mark.parametrize("dtype", DTYPES)
def test_quant_fp8_per_tensor_segment_m(seg_rows, K, transpose, quant_dtype, dtype):
    _check(_input(seg_rows, K, dtype), seg_rows, quant_dtype, transpose)


@pytest.mark.parametrize("pow_2, epsilon", [(True, 0.0), (False, 1e-2), (True, 1e-2)])
def test_quant_fp8_per_tensor_segment_m_scale_options(pow_2, epsilon):
    seg_rows = [300, 0, 77, 512]
    x = _input(seg_rows, 256, torch.bfloat16)
    _check(x, seg_rows, torch.float8_e4m3fn, pow_2=pow_2, epsilon=epsilon)


@pytest.mark.parametrize("block_size", [1, 64, 256])
def test_quant_fp8_per_tensor_segment_m_block_size(block_size):
    seg_rows = [300, 0, 77, 128]
    x = _input(seg_rows, 256, torch.bfloat16)
    _check(x, seg_rows, torch.float8_e4m3fn, block_size=block_size)


@pytest.mark.parametrize("quant_dtype", FP8)
@pytest.mark.parametrize("dtype", DTYPES)
def test_quant_fp8_per_tensor_segment_m_non_finite_and_tiny(quant_dtype, dtype):
    """An overflow in one segment stays visible there and does not change the others.
    The scale of the last segment does not fit in FP32."""
    seg_rows, K = [40] * 6, 256
    torch.manual_seed(0)
    x = torch.randn((240, K), dtype=torch.float32, device="cuda")
    x[33, 17] = float("inf")
    x[73, 17] = float("-inf")
    x[113, 17] = float("nan")
    # Finite, and larger than the limit of both formats at a scale of 1.
    x[34, 18] = x[74, 18] = -1e5
    x[160:200] = float("nan")
    x[200:] *= 1e-38
    _check(x.to(dtype), seg_rows, quant_dtype)


def test_quant_fp8_per_tensor_segment_m_config_of_input_device(monkeypatch):
    """The config is that of the GPU of x, not of the arch that the process cached."""
    monkeypatch.setattr(arch_info, "_CACHED_ARCH", "gfx942")
    seg_rows = [40, 0, 7]
    _check(_input(seg_rows, 256, torch.bfloat16), seg_rows, torch.float8_e4m3fn)


class _LaunchDevice:
    """Records the current device at each launch of a kernel."""

    def __init__(self, kernel, devices):
        self.kernel, self.devices = kernel, devices

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.devices.append(torch.cuda.current_device())
            return self.kernel[grid](*args, **kwargs)

        return launch


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
def test_quant_fp8_per_tensor_segment_m_other_device(monkeypatch):
    """x is not on the current device. GPUs that can read each other's memory give the
    right values from the wrong GPU too, so check the device of the launches."""
    devices = []
    for name in ("tile_amax", "fp8_scale", "fp8_cast"):
        name = f"_segment_{name}_kernel"
        kernel = _LaunchDevice(getattr(segment_quant, name), devices)
        monkeypatch.setattr(segment_quant, name, kernel)
    seg_rows = [300, 0, 77]
    x = _input(seg_rows, 256, torch.bfloat16).to("cuda:1")
    with torch.cuda.device(0):
        _check(x, seg_rows, torch.float8_e4m3fn)
        assert torch.cuda.current_device() == 0
    assert devices == [1, 1, 1]


def _valid_args():
    x = torch.ones((40, 64), dtype=torch.bfloat16, device="cuda")
    return {"x": x, **dict(zip(("seg_indptr", "tile_seg_indptr"), make_indptrs([40])))}


@pytest.mark.parametrize(
    "name, change, match",
    [
        ("x", lambda x: x.T, "contiguous 2-D"),
        ("x", lambda x: x[:, ::2], "contiguous 2-D"),
        ("x", lambda x: x[None], "contiguous 2-D"),
        ("x", lambda x: x.cpu(), "on a GPU"),
        ("x", lambda x: x[:, :0], "at least one column"),
        ("x", lambda x: x.half(), "bfloat16 or float32"),
        *(
            case
            for name in ("seg_indptr", "tile_seg_indptr")
            for case in (
                (name, lambda t: t.long(), f"^{name} must"),
                (name, lambda t: t.cpu(), f"^{name} must"),
                (name, lambda t: t[None], f"^{name} must"),
                (name, lambda t: t[:1], f"^{name} must"),
                (name, lambda t: t.repeat(2)[::2], f"^{name} must"),
            )
        ),
        ("tile_seg_indptr", lambda t: t.repeat(2), "^tile_seg_indptr must"),
    ],
)
def test_quant_fp8_per_tensor_segment_m_rejects_tensor(name, change, match):
    args = _valid_args()
    args[name] = change(args[name])
    with pytest.raises(ValueError, match=match):
        quant_fp8_per_tensor_segment_m(**args)


@pytest.mark.parametrize(
    "option, value",
    [("block_size", b) for b in (-32, 0, 48, 512, 16384)]
    + [("quant_dtype", d) for d in (torch.float8_e4m3fnuz, torch.int8)],
)
def test_quant_fp8_per_tensor_segment_m_rejects_option(option, value):
    with pytest.raises(ValueError, match=f"^{option} must"):
        quant_fp8_per_tensor_segment_m(**_valid_args(), **{option: value})
