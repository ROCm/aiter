# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The FlyDSL MoE stage launches run outside torch-function modes on gfx950.

``torch.set_default_device`` (ATOM's ModelRunner, the MoE tuner) installs one,
and every tensor attribute read then passes its Python hook.
"""

import unittest
from unittest import mock

import torch
from torch.overrides import TorchFunctionMode

from aiter.ops.flydsl import moe_kernels


class _CountingMode(TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.calls += 1
        return func(*args, **(kwargs or {}))


def _stage(a, out=None):
    """What a stage launch reads of its operands."""
    _ = a.shape, a.dtype, a.device, a.is_contiguous()
    return out


class TestStagesOutsideTorchFunctionMode(unittest.TestCase):
    def _calls(self, on_gfx950):
        a, out = torch.zeros(2, 128), torch.zeros(2, 4)
        stage = moe_kernels._outside_torch_function_modes_on_gfx950(_stage)
        with (
            mock.patch.object(moe_kernels, "_ON_GFX950", on_gfx950),
            _CountingMode() as mode,
        ):
            self.assertIs(stage(a, out=out), out)
        return mode.calls

    def test_gfx950(self):
        self.assertEqual(self._calls(True), 0)

    def test_other_archs_are_unchanged(self):
        self.assertGreater(self._calls(False), 0)

    def test_both_stages_are_wrapped(self):
        for stage in (
            moe_kernels._flydsl_moe_stage1_impl,
            moe_kernels._flydsl_moe_stage2_impl,
        ):
            self.assertTrue(hasattr(stage, "__wrapped__"), stage.__name__)


if __name__ == "__main__":
    unittest.main()
