# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Which wire rows the S1F fused stage-1 kernel can be built for.

Two compile-time limits decide it, and both must be answered before the kernel
is built so that a shape that does not fit keeps dispatch and GEMM1 separate
instead of raising inside the JIT:

* packed A: one storer op may not issue more VMEM stores than a wave can have
  outstanding (``s_wait_storecnt`` is 6 bits wide);
* the producer's slot ring aliases the GEMM arena and has to fit it.

Requires flydsl (importing the kernels pulls it in). No GPU: ``GPU_ARCHS`` and
``CU_NUM`` stand in for the device.

Run:
    GPU_ARCHS=gfx1250 CU_NUM=256 python3 -m unittest \
        op_tests.tuning_tests.test_s1f_ring_fits -v
"""

import os
import unittest
from types import SimpleNamespace

os.environ.setdefault("GPU_ARCHS", "gfx1250")
os.environ.setdefault("CU_NUM", "256")

try:
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.s1f_ctl import (
        _S1F_ARENA_BYTES,
        _S1F_VARIANTS,
        _wire_row,
        s1f_packed_a_fits,
        s1f_producer_lds,
        s1f_ring_fits,
    )

    _IMPORT_ERR = None
except Exception as e:  # noqa: BLE001
    _IMPORT_ERR = e


def _fp4_row(hidden: int):
    """(payload bytes, e8m0 bytes) of an fp4 wire row."""
    return hidden // 2, hidden // 32


@unittest.skipIf(_IMPORT_ERR is not None, f"import failed: {_IMPORT_ERR}")
class S1fWireRowLimitsTest(unittest.TestCase):
    def test_arena_table_covers_every_variant(self):
        self.assertEqual(set(_S1F_ARENA_BYTES), set(_S1F_VARIANTS))

    def test_packed_a_store_limit(self):
        # DSV4.1 Flash (5120) and V4-Pro / DSR1 (7168) keep packed A; the rows
        # whose storer op needs more than 63 stores run without it.
        for hidden, fits in (
            (4096, True),
            (5120, True),
            (6144, True),
            (7168, True),
            (7680, False),
            (8192, False),
        ):
            with self.subTest(hidden=hidden):
                self.assertEqual(s1f_packed_a_fits(*_fp4_row(hidden)), fits)

    def test_ring_fits_the_arena_by_tile(self):
        # Measured arenas: tile 64 has the smallest (133632 B). Hidden 7168
        # (3840 B rows) fits every tile; 7680 (4096 B rows, 136320 B of
        # producer LDS) does not fit tile 64 -- the failure this gate replaces.
        tiles = sorted(_S1F_VARIANTS)
        for hidden, bad in (
            (5120, ()),
            (7168, ()),
            (7680, (64,)),
            (8192, (64,)),
        ):
            payload, scale = _fp4_row(hidden)
            wire = _wire_row(
                SimpleNamespace(
                    dispatch_token_nbytes=payload, dispatch_scale_nbytes=scale
                )
            )
            with self.subTest(hidden=hidden):
                self.assertEqual(
                    [t for t in tiles if not s1f_ring_fits(t, wire)], list(bad)
                )

    def test_producer_lds_matches_the_kernel(self):
        # 4 slots x 8 rows x row bytes + 5248 B of records and counters; the
        # kernel reported 128128 B (hidden 7168) and 136320 B (hidden 7680).
        self.assertEqual(s1f_producer_lds(3840), 128128)
        self.assertEqual(s1f_producer_lds(4096), 136320)


if __name__ == "__main__":
    unittest.main()
