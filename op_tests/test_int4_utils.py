# SPDX-License-Identifier: MIT

import unittest

import torch

from aiter.int4_utils import convert_int8_to_uint32_int4


class TestInt4Packing(unittest.TestCase):
    def test_pack_last_dimension(self):
        for shape in [(16,), (3, 16), (2, 3, 16), (2, 3, 4, 64)]:
            with self.subTest(shape=shape):
                values = torch.arange(16, dtype=torch.int8) - 8
                x = values.repeat(*shape[:-1], shape[-1] // 16)
                packed = convert_int8_to_uint32_int4(x)
                self.assertEqual(packed.dtype, torch.uint32)
                self.assertEqual(packed.shape, (*shape[:-1], shape[-1] // 8))

                # Decode each nibble independently, including the sign bit.
                shifts = torch.arange(0, 32, 4)
                nibbles = (packed.long().unsqueeze(-1) >> shifts) & 15
                unpacked = ((nibbles ^ 8) - 8).reshape(shape)
                torch.testing.assert_close(unpacked, x.long())


if __name__ == "__main__":
    unittest.main()
