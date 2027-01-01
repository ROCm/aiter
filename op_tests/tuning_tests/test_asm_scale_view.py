# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only tests for the per-expert e8m0 scale view of the ASM 1-stage MoE."""

import unittest

import torch

from aiter.moev2.segments.asm import _per_expert_scale


class TestPerExpertScale(unittest.TestCase):
    def test_exact_size_is_viewed_per_expert(self):
        scale = torch.zeros(8 * 64 * 16, dtype=torch.uint8)
        self.assertEqual(_per_expert_scale(scale, 8, 64, 16).shape, (8, 64 * 16))

    def test_drops_row_padding_after_the_last_expert(self):
        # shuffle_scale pads E * rows (513 * 320 = 164160) up to 256 rows, which
        # is no longer divisible by E.
        E, rows, cols = 513, 320, 80
        padded_rows = (E * rows + 255) // 256 * 256
        self.assertNotEqual(padded_rows % E, 0)
        scale = torch.arange(padded_rows * cols, dtype=torch.int32).to(torch.uint8)
        scale = scale.view(padded_rows, cols)
        out = _per_expert_scale(scale, E, rows, cols)
        self.assertEqual(out.shape, (E, rows * cols))
        self.assertTrue(torch.equal(out.reshape(-1), scale.reshape(-1)[: E * rows * cols]))

    def test_column_padding_is_part_of_each_expert(self):
        # 5 columns are padded to 8 per row, inside every expert.
        E, rows, cols = 513, 2560, 5
        scale = torch.zeros(E * rows, 8, dtype=torch.uint8)
        self.assertEqual(_per_expert_scale(scale, E, rows, cols).shape, (E, rows * 8))


if __name__ == "__main__":
    unittest.main()
