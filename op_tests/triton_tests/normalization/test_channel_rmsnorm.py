# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import glob

import pytest
import torch
import torch.nn.functional as F

from aiter.ops.triton.normalization.channel_rmsnorm import (
    _get_config,
    channel_rmsnorm,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir

_ACT = {None: lambda t: t, "silu": F.silu, "gelu": F.gelu}
_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def _has_config() -> bool:
    """Return whether the running architecture ships a channel_rmsnorm config."""
    cfg_dir = resolve_config_dir("normalization", "channel_rmsnorm")
    return load_config_json(f"{cfg_dir}/DEFAULT.json", required=False) is not None


def torch_channel_rmsnorm_ref(x, gamma, bias=None, activation=None, eps=1e-12):
    """diffusers WanRMS_norm(channel_first=True), then the activation."""
    C = x.shape[1]
    shape = (C,) + (1,) * (x.dim() - 2)
    xf = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    y = F.normalize(xf, dim=1, eps=eps).to(x.dtype)
    y = y * C**0.5 * gamma.view(shape)
    if bias is not None:
        y = y + bias.view(shape)
    return _ACT[activation](y)


def generate_channel_rmsnorm_inputs(shape, dtype, has_bias, device="cuda"):
    """(x, gamma, bias) with a non-default gamma. Shared with the benchmark."""
    torch.manual_seed(0)
    C = shape[1]
    x = torch.randn(shape, dtype=dtype, device=device)
    gamma = 1.0 + 0.5 * torch.randn(C, dtype=dtype, device=device)
    bias = 0.1 * torch.randn(C, dtype=dtype, device=device) if has_bias else None
    return x, gamma, bias


# Exercise input layouts and the one-pass and two-pass reductions in fp32.
_SHAPES = [
    (1, 96, 2, 30, 52),
    (1, 384, 1, 60, 104),
    (2, 192, 3, 17, 33),
    (1, 1024, 1, 22, 40),
    (1, 1000, 2, 9, 11),
    (1, 2048, 1, 8, 8),
    (2, 64, 17, 33),
    (5, 3),
    (1, 16, 0, 4, 4),
]
_CASES = [(shape, torch.float32, False, None) for shape in _SHAPES] + [
    (_SHAPES[0], torch.float32, True, "gelu"),
    (_SHAPES[2], torch.bfloat16, True, None),
    (_SHAPES[2], torch.bfloat16, False, "silu"),
    (_SHAPES[4], torch.float16, True, "silu"),
    (_SHAPES[5], torch.float32, True, "silu"),
]


@pytest.mark.parametrize("shape, dtype, has_bias, activation", _CASES)
def test_channel_rmsnorm(shape, dtype, has_bias, activation):
    if not _has_config():
        pytest.skip(f"no channel_rmsnorm config for {get_arch()}")
    x, gamma, bias = generate_channel_rmsnorm_inputs(shape, dtype, has_bias)
    ref = torch_channel_rmsnorm_ref(x, gamma, bias, activation)
    out = channel_rmsnorm(x, gamma, bias, activation)
    assert out.shape == x.shape and out.dtype == x.dtype
    if dtype == torch.float32:
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    else:
        # The fp32 sum order differs from PyTorch. A few normalized values round
        # one step apart, and sqrt(C) * gamma makes that up to three output steps.
        torch.testing.assert_close(out, ref, rtol=2e-2, atol=5e-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_channel_rmsnorm_zero_rows(dtype):
    """A zero channel vector gives zero, not NaN: the norm is bounded by eps."""
    if not _has_config():
        pytest.skip(f"no channel_rmsnorm config for {get_arch()}")
    x, gamma, _ = generate_channel_rmsnorm_inputs((1, 96, 1, 8, 8), dtype, False)
    x[:, :, :, 0, :] = 0
    ref = torch_channel_rmsnorm_ref(x, gamma, None, "silu")
    out = channel_rmsnorm(x, gamma, None, "silu")
    assert not out.isnan().any()
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


def _specialized_buckets():
    """(C, dtype, S, config) of each bucket in this arch's specialized files."""
    cfg_dir = resolve_config_dir("normalization", "channel_rmsnorm")
    buckets = []
    for path in sorted(glob.glob(f"{cfg_dir}/channel_rmsnorm-C=*.json")):
        C = int(path.rsplit("C=", 1)[1].removesuffix(".json"))
        for tag, table in load_config_json(path).items():
            bounds = [int(k.removeprefix("S_LEQ_")) for k in table if k != "any"]
            for key, config in table.items():
                # S on the bound of the bucket, or past the last bound for "any".
                if key == "any":
                    S = max(bounds, default=0) + 64
                else:
                    S = int(key.removeprefix("S_LEQ_"))
                buckets.append((C, _DTYPES[tag], S, config))
    return buckets


def test_channel_rmsnorm_specialized_configs():
    """Each specialized bucket is the config read, and the result is correct."""
    buckets = _specialized_buckets()
    if not buckets:
        pytest.skip(f"no specialized channel_rmsnorm config for {get_arch()}")
    for C, dtype, S, config in buckets:
        assert _get_config(C, S, dtype) == config, (C, dtype, S)
        x, gamma, bias = generate_channel_rmsnorm_inputs((1, C, S), dtype, True)
        ref = torch_channel_rmsnorm_ref(x, gamma, bias, "silu")
        out = channel_rmsnorm(x, gamma, bias, "silu")
        if dtype == torch.float32:
            torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
        else:
            torch.testing.assert_close(out, ref, rtol=2e-2, atol=5e-2)


@pytest.mark.parametrize("channels", [16, 2048])
def test_channel_rmsnorm_nan(channels):
    """A NaN affects the entire channel vector and no other position."""
    if not _has_config():
        pytest.skip(f"no channel_rmsnorm config for {get_arch()}")
    x, gamma, _ = generate_channel_rmsnorm_inputs(
        (1, channels, 5), torch.float32, False
    )
    x[0, -1, 2] = float("nan")
    ref = torch_channel_rmsnorm_ref(x, gamma)
    out = channel_rmsnorm(x, gamma)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5, equal_nan=True)


def test_channel_rmsnorm_empty_activation():
    if not _has_config():
        pytest.skip(f"no channel_rmsnorm config for {get_arch()}")
    x, gamma, _ = generate_channel_rmsnorm_inputs((1, 16, 5), torch.float32, False)
    out = channel_rmsnorm(x, gamma, activation="")
    torch.testing.assert_close(out, torch_channel_rmsnorm_ref(x, gamma))


def test_channel_rmsnorm_large_spatial_offset():
    if not _has_config():
        pytest.skip(f"no channel_rmsnorm config for {get_arch()}")
    # Two BF16 tensors of just over 4 GiB each. Only check the tail.
    size = 2**31 + 65
    if torch.cuda.mem_get_info()[0] < 4 * size + 2**30:
        pytest.skip("Insufficient free memory for two large BF16 tensors")
    x = torch.ones((1, 1, size), dtype=torch.bfloat16, device="cuda")
    x[..., 2**31 :] = -1
    gamma = torch.ones(1, dtype=x.dtype, device=x.device)
    out = channel_rmsnorm(x, gamma)
    torch.testing.assert_close(out[..., -129:], x[..., -129:])
