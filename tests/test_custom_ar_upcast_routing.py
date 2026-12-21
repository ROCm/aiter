# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The host-side routes of the all-reduce into fp32 and of the fused all-reduce
+ short convolution: which kernels custom_all_reduce(x, out_dtype=fp32) takes
above the Lamport one-shot's cap, and the archs launch_fused_allreduce_short_conv
runs on. No GPU or process group is needed: the communicator is a stub and the
ops are mocks.
"""

import pytest
import torch

from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
from aiter.ops import custom_all_reduce as ops


def _comm(is_gfx1250, world_size):
    """A communicator whose size gates admit every input and whose
    _all_reduce_out_of_place records (input dtype, out dtype)."""
    ca = CustomAllreduce.__new__(CustomAllreduce)
    ca.disabled = False
    ca._ptr = 0  # close() disposes nothing
    ca.world_size = world_size
    ca._is_gfx1250 = is_gfx1250
    ca.lamport_enabled = False
    ca._lamport_upcast_max_bytes = 0
    ca._IS_CAPTURING = False
    ca.calls = []
    ca.should_custom_ar = lambda inp, prefill_support=False: True
    ca._fits_custom_ar_size = lambda inp, prefill_support=False: True
    ca.select_lamport_ar = lambda inp: None
    ca._should_fly_oneshot = lambda inp, use_new, open_fp8_quant: False

    def out_of_place(inp, out_dtype, use_new, open_fp8_quant):
        ca.calls.append((inp.dtype, out_dtype))
        return torch.zeros(inp.shape, dtype=out_dtype)

    ca._all_reduce_out_of_place = out_of_place
    return ca


@pytest.mark.parametrize(
    "is_gfx1250,world_size,use_new,route",
    [
        (False, 2, True, "upcast"),
        (False, 4, True, "upcast"),
        (False, 8, True, "upcast"),
        (True, 2, True, "cast"),  # gfx1250's kernels have no upcast form
        (True, 4, True, "cast"),
        (True, 8, True, "cast"),
        (False, 6, True, "cast"),  # nor do 6 ranks
        (False, 8, False, "cast"),  # nor use_new off
    ],
)
def test_fp32_out_above_the_one_shot_cap(is_gfx1250, world_size, use_new, route):
    """Above the cap: the kernels into fp32 read the bf16 input, or the cast
    input goes to the plain all-reduce, custom_all_reduce(x.float())."""
    ca = _comm(is_gfx1250, world_size)
    x = torch.zeros(8, 512, dtype=torch.bfloat16)
    out = ca.custom_all_reduce(x, use_new, out_dtype=torch.float32)
    assert out.dtype == torch.float32
    want = (torch.bfloat16 if route == "upcast" else torch.float32, torch.float32)
    assert ca.calls == [want]


def _short_conv_operands():
    rows, dim = 8, 16
    bf16 = torch.bfloat16
    return {
        "_fa": 0,
        "inp": torch.zeros(rows, dim, dtype=bf16),
        "attention": torch.zeros(rows, dim, dtype=bf16),
        "weight": torch.zeros(dim, 4, dtype=bf16),
        "conv_state": torch.zeros(rows + 1, 3, dim, dtype=bf16),
        "conv_state_indices": torch.arange(1, rows + 1),
        "has_state": torch.ones(rows, dtype=torch.bool),
        "scale": 1.0,
    }


@pytest.mark.parametrize(
    "gfx,runs",
    [("gfx942", True), ("gfx950", True), ("gfx1250", False), ("gfx90a", False)],
)
def test_fused_short_conv_launcher_arch(monkeypatch, gfx, runs):
    """The launcher calls the op on gfx942 and gfx950 only, and raises
    elsewhere before any call."""
    calls = []
    # raising=False: a build without the check has no get_gfx_runtime here
    monkeypatch.setattr(ops, "get_gfx_runtime", lambda: gfx, raising=False)
    monkeypatch.setattr(ops, "fused_allreduce_short_conv", lambda *a: calls.append(a))
    if runs:
        ops.launch_fused_allreduce_short_conv(**_short_conv_operands())
        assert len(calls) == 1
    else:
        with pytest.raises(RuntimeError, match=f"not {gfx}"):
            ops.launch_fused_allreduce_short_conv(**_short_conv_operands())
        assert not calls
