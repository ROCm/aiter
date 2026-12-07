# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The cached FlyDSL GEMM launches run outside torch-function modes.

``torch.set_default_device`` (ATOM's ModelRunner, the MoE tuner) installs one,
and every tensor attribute read then passes its Python hook: about 0.6 us each
on MI355X, 16 us of a 22 us host-bound launch.
"""

import unittest

import torch
from torch.overrides import TorchFunctionMode

import aiter.ops.gemm_op_a8w8 as gemm_a8w8


class _CountingMode(TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.calls += 1
        return func(*args, **(kwargs or {}))


def _cached_launch(XQ, WQ, x_scale, w_scale, Out, *_):
    """What a cached launch reads of its operands."""
    for t in (XQ, WQ, x_scale, w_scale, Out):
        _ = t.shape, t.dtype, t.device, t.is_contiguous()
    return True


class TestCachedLaunchOutsideTorchFunctionMode(unittest.TestCase):
    def setUp(self):
        self.operands = (
            torch.zeros(2, 128, dtype=torch.int8),
            torch.zeros(4, 128, dtype=torch.int8),
            torch.ones(2, 1),
            torch.ones(1, 4),
            torch.zeros(2, 4, dtype=torch.bfloat16),
        )

    def _calls(self, slot, entry, *tail):
        saved = getattr(gemm_a8w8, slot)
        setattr(gemm_a8w8, slot, _cached_launch)
        try:
            with _CountingMode() as mode:
                out = entry(*self.operands, *tail)
        finally:
            setattr(gemm_a8w8, slot, saved)
        self.assertIs(out, self.operands[4])
        return mode.calls

    def test_the_mode_sees_attribute_reads(self):
        with _CountingMode() as mode:
            _cached_launch(*self.operands)
        self.assertGreater(mode.calls, 0)

    def test_a8w8(self):
        calls = self._calls(
            "_flydsl_a8w8_launch_1wave", gemm_a8w8.gemm_a8w8_flydsl, "name"
        )
        self.assertEqual(calls, 0)

    def test_bpreshuffle(self):
        calls = self._calls(
            "_flydsl_bpreshuffle_launch_1wave",
            gemm_a8w8.gemm_a8w8_bpreshuffle_flydsl,
            {"kernelName": "name"},
        )
        self.assertEqual(calls, 0)

    def test_blockscale(self):
        calls = self._calls(
            "_flydsl_blockscale_launch_1wave",
            gemm_a8w8.gemm_a8w8_blockscale_flydsl,
            {"kernelName": "name"},
            True,
        )
        self.assertEqual(calls, 0)


if __name__ == "__main__":
    unittest.main()
