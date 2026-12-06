# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for the published chunk_fwd_kernel_o_opt_vk tiles.

The 80-CU gfx942 tree lists the Qwen3.8 shapes. Only those exact shapes launch the
tile, and they skip the autotuner. Other shapes, models and devices keep the
autotuned kernel. The rule loader and the dispatch are module internals. All
launches go through the public chunk_gated_delta_rule_opt_vk.
"""

import pytest
import torch
import torch.nn.functional as F
import triton

from aiter.ops.triton._triton_kernels.gated_delta_net.prefill import chunk_o
from aiter.ops.triton.gated_delta_net import chunk_gated_delta_rule_opt_vk

QWEN38_HEADS = [(48, 16), (24, 8), (12, 4), (6, 2)]  # (H, Hg) at TP1/2/4/8
K = V = 128
BT = 64
TILES_80CU = chunk_o._opt_vk_shape_tiles(arch="gfx942", cu_num=80)


def _tile(cfg):
    return cfg.kwargs["BK"], cfg.kwargs["BV"], cfg.num_warps, cfg.num_stages


def test_published_tiles_are_the_qwen38_shapes_of_80cu_gfx942():
    assert set(TILES_80CU) == {(H, Hg, K, V, BT) for H, Hg in QWEN38_HEADS}
    assert {_tile(c) for c in TILES_80CU.values()} == {(64, 128, 4, 1)}


@pytest.mark.parametrize("arch,cu_num", [("gfx942", 304), ("gfx942", None)])
def test_no_published_tiles_on_other_trees(arch, cu_num):
    assert chunk_o._opt_vk_shape_tiles(arch=arch, cu_num=cu_num) == {}


def test_tile_only_for_the_exact_shape_without_autotuning(monkeypatch):
    monkeypatch.setattr(chunk_o, "_OPT_VK_SHAPE_TILES", TILES_80CU)
    monkeypatch.setattr(chunk_o, "GATED_DELTA_RULE_TRITON_AUTOTUNE", False)
    qwen38_tp2 = (24, 8, K, V, BT)
    assert chunk_o._opt_vk_published_tile(*qwen38_tp2) is TILES_80CU[qwen38_tp2]
    # same H, other Hg; Qwen3-Next TP2; another chunk size
    for shape in ((24, 12, K, V, BT), (16, 8, K, V, BT), (24, 8, K, V, 128)):
        assert chunk_o._opt_vk_published_tile(*shape) is None
    monkeypatch.setattr(chunk_o, "GATED_DELTA_RULE_TRITON_AUTOTUNE", True)
    assert chunk_o._opt_vk_published_tile(*qwen38_tp2) is None


def test_autotune_key_separates_hg():
    """A tuned choice is per (H, Hg), like the published tiles."""
    tuner = chunk_o.chunk_fwd_kernel_o_opt_vk
    while not isinstance(tuner, triton.runtime.Autotuner):
        tuner = tuner.fn
    assert "Hg" in tuner.keys and "H" in tuner.keys


class _LaunchSpy:
    """Records which launcher chunk_fwd_o_opt_vk uses and the tile it passes."""

    def __init__(self, name, kernel, log):
        self.name, self.kernel, self.log = name, kernel, log

    def __getitem__(self, grid):
        def launch(**kwargs):
            keys = ("BK", "BV", "num_warps", "num_stages")
            self.log.append((self.name, tuple(kwargs.get(n) for n in keys)))
            return self.kernel[grid](**kwargs)

        return launch


def _spy(monkeypatch):
    log = []
    for attr, name in (
        ("chunk_fwd_kernel_o_opt_vk", "autotuned"),
        ("_chunk_fwd_kernel_o_opt_vk_tile", "tile"),
    ):
        monkeypatch.setattr(
            chunk_o, attr, _LaunchSpy(name, getattr(chunk_o, attr), log)
        )
    return log


def _run_public(H, Hg, T=256):
    """chunk_gated_delta_rule_opt_vk (the public op) on one Qwen3.8-shaped sequence."""
    torch.manual_seed(H * 100 + Hg)
    # bf16 activations, fp32 gate and state, as the model passes them
    f32 = {"dtype": torch.float32, "device": "cuda"}
    bf16 = torch.bfloat16
    q = F.normalize(torch.randn(1, T, Hg, K, **f32), dim=-1).to(bf16)
    k = F.normalize(torch.randn(1, T, Hg, K, **f32), dim=-1).to(bf16)
    v = torch.randn(1, T, H, V, **f32).to(bf16)
    g = F.logsigmoid(torch.rand(1, T, H, **f32))
    beta = torch.rand(1, T, H, **f32).sigmoid().to(bf16)
    h0 = torch.randn(1, H, V, K, **f32) * 0.1
    o, ht = chunk_gated_delta_rule_opt_vk(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=K**-0.5,
        initial_state=h0,
        output_final_state=True,
        cu_seqlens=torch.tensor([0, T], dtype=torch.int32, device="cuda"),
    )
    torch.cuda.synchronize()
    return o, ht


_device_has_tiles = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not chunk_o._OPT_VK_SHAPE_TILES
    or chunk_o.GATED_DELTA_RULE_TRITON_AUTOTUNE,
    reason="this device publishes no chunk_o tiles (or autotuning is on)",
)


@_device_has_tiles
@pytest.mark.parametrize("H,Hg", QWEN38_HEADS)
def test_qwen38_launches_the_tile_with_bit_identical_output(monkeypatch, H, Hg):
    log = _spy(monkeypatch)
    o, ht = _run_public(H, Hg)
    assert log == [("tile", _tile(chunk_o._OPT_VK_SHAPE_TILES[(H, Hg, K, V, BT)]))]

    # the same call on the autotuned kernel (its first candidate)
    monkeypatch.setattr(chunk_o, "_OPT_VK_SHAPE_TILES", {})
    log.clear()
    o_ref, ht_ref = _run_public(H, Hg)
    assert [name for name, _ in log] == ["autotuned"]
    assert torch.isfinite(o.float()).all()
    assert torch.equal(o, o_ref), "output differs from the autotuned kernel"
    assert torch.equal(ht, ht_ref), "final state differs from the autotuned kernel"


@_device_has_tiles
@pytest.mark.parametrize("H,Hg", [(32, 16), (16, 8), (24, 12)])
def test_other_shapes_keep_the_autotuned_kernel(monkeypatch, H, Hg):
    """Qwen3-Next TP1/TP2 and a same-H, other-Hg shape."""
    log = _spy(monkeypatch)
    o, _ = _run_public(H, Hg)
    assert [name for name, _ in log] == ["autotuned"]
    assert torch.isfinite(o.float()).all()


@_device_has_tiles
def test_published_tile_logs_no_autotuning(monkeypatch, capfd):
    """CI runs the Triton tests with TRITON_PRINT_AUTOTUNING=1 and fails on its log."""
    knobs = getattr(triton, "knobs", None)
    if knobs is None or not hasattr(knobs.autotuning, "print"):
        pytest.skip("this Triton has no autotuning.print knob")
    monkeypatch.setattr(knobs.autotuning, "print", True)
    # start from an empty tuning cache, so that a launch through the autotuner
    # would tune and log here instead of hitting an earlier result
    tuner = chunk_o.chunk_fwd_kernel_o_opt_vk
    while not isinstance(tuner, triton.runtime.Autotuner):
        tuner = tuner.fn
    monkeypatch.setattr(tuner, "cache", {})
    monkeypatch.setattr(tuner, "cache_results", False, raising=False)
    capfd.readouterr()
    for H, Hg in QWEN38_HEADS:
        _run_public(H, Hg)
    assert "Triton autotuning for function" not in capfd.readouterr().out
