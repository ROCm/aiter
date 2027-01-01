# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Exercise SageAttention dispatch without allocating video-sized tensors."""

import inspect

import pytest
from conftest import requires_built_aiter

requires_built_aiter()

import torch

from aiter.ops.triton.attention import fav3_sage as sage


@pytest.fixture
def dispatch(monkeypatch):
    # Record the tiles used to size the scales and the full launch configuration.
    launch = inspect.signature(sage.fav3_sage_func)
    tiles = []
    configs = []

    def quant(q, k, v, *args, BLKQ, BLKK, **kwargs):
        tiles.append((BLKQ, BLKK))

        def scales(x, block):
            b, s, h, _ = x.shape
            return x.new_empty((b, h, (s + block - 1) // block), dtype=torch.float32)

        return q, scales(q, BLKQ), k, scales(k, BLKK), v, None

    def attention(*args, **kwargs):
        call = launch.bind(*args, **kwargs)
        configs.append(call.arguments["config"])
        return call.arguments["q"], None

    monkeypatch.setattr(sage, "sage_quant", quant)
    monkeypatch.setattr(sage, "fav3_sage_func", attention)

    def run(
        s, h=32, d=64, *, batch=1, kv_len=None, kv_heads=None, arch="gfx1100", **kw
    ):
        monkeypatch.setattr(sage.arch_info, "get_arch", lambda: arch)
        q = torch.empty((batch, s, h, d), dtype=torch.bfloat16, device="meta")
        k = q.new_empty((batch, kv_len or s, kv_heads or h, d))
        sage.fav3_sage_wrapper_func(q, k, k, v_dtype=torch.float16, **kw)
        (config,) = configs
        assert tiles == [(config["BLOCK_M"], config["BLOCK_N"])]
        return config

    return run


@pytest.mark.parametrize(
    "s,h,d,long_default",
    [
        (6144, 32, 64, False),
        (6975, 56, 128, False),
        (13376, 32, 64, True),
        (13376, 32, 128, True),
    ],
)
def test_exact_shape_overrides_default(dispatch, s, h, d, long_default):
    table = sage._SAGE_FWD_TABLES["gfx1100"]
    expected = table["fwd"].copy()
    if long_default:
        expected.update(table["fwd_long"]["config"])
    expected.update(table["fwd_tuned"][f"B=1,S={s},H={h},D={d}"])
    assert dispatch(s, h, d) == expected


@pytest.mark.parametrize(
    "s,long_default", [(13375, False), (13376, True), (13377, True)]
)
def test_length_cutoff_without_exact_match(dispatch, s, long_default):
    table = sage._SAGE_FWD_TABLES["gfx1100"]
    expected = table["fwd"].copy()
    if long_default:
        expected.update(table["fwd_long"]["config"])
    assert dispatch(s, batch=2) == expected


def test_explicit_config_wins(dispatch):
    explicit = sage.get_sage_fwd_configs(block_m=64, block_n=32)
    assert dispatch(13376, config=explicit.copy()) == explicit


@pytest.mark.parametrize(
    "kwargs",
    [
        {"causal": True},
        {"window_size": (128, 128)},
        {"kv_len": 13375},
        {"kv_heads": 8},
        {"block_lut": (torch.empty(0, dtype=torch.int32, device="meta"),) * 3},
    ],
)
def test_excluded_calls_keep_default(dispatch, kwargs):
    assert dispatch(13376, **kwargs) == sage._SAGE_FWD_TABLES["gfx1100"]["fwd"]


@pytest.mark.parametrize("arch", ["gfx942", "gfx950", "gfx1101"])
def test_other_architectures_keep_default(dispatch, arch):
    table = sage._SAGE_FWD_TABLES.get(arch, sage._SAGE_FWD_TABLES["gfx942"])
    assert dispatch(13376, arch=arch) == table["fwd"]
