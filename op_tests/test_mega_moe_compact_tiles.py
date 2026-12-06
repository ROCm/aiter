# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU unit tests for the GEMM1 tiles the compact-plan LDS cap may resolve to.

``_lds_raise_candidates`` is pure Python: no GPU, no kernel build. The MegaMoE
benches that reach it need several GPUs and are not part of standard CI.
"""

import sys

import pytest

pytest.importorskip("flydsl", reason="the MegaMoE dispatch is built with FlyDSL")
pytest.importorskip("mori", reason="the MegaMoE dispatch imports mori at module load")

from aiter.ops.flydsl.kernels.mega_moe_gfx1250.stages.dispatch_compact import (
    _lds_raise_candidates,
)

# The stage-1 tiles of main, and of a tree that also carries the 96-row variant.
VARIANTS = ((16, 32, 64, 128, 256), (16, 32, 64, 96, 128, 256))
# (tile_m, tile_m2) of grouped-GEMM CSV rows, including tiles that are not a
# stage-1 variant and rows whose two stages differ.
ROW_TILES = (
    (16, 16),
    (32, 32),
    (64, 64),
    (96, 96),
    (128, 128),
    (128, 64),
    (256, 64),
    (256, 256),
    (48, 48),
    (192, 96),
)


@pytest.mark.parametrize("variants", VARIANTS)
@pytest.mark.parametrize("tile_m,tile_m2", ROW_TILES)
def test_own_tile_first_and_alignment_kept(variants, tile_m, tile_m2):
    cands = _lds_raise_candidates(tile_m, tile_m2, variants)
    # A tile whose plan fits is never replaced, variant or not.
    assert cands[0] == tile_m
    assert list(cands) == sorted(set(cands))
    for cand in cands[1:]:
        assert cand in variants
        # fused_moe rejects a plan alignment the row's tiles do not divide.
        align = max(cand, tile_m2)
        assert align % tile_m == 0, (tile_m, tile_m2, cand)
        assert align % tile_m2 == 0, (tile_m, tile_m2, cand)


def test_96_row_tile_is_not_raised_to_128():
    """DSv4.1-Flash prefill rows are 96 / 96; 128 would fail the alignment check."""
    for variants in VARIANTS:
        assert _lds_raise_candidates(96, 96, variants) == (96,)


def test_decode_tiles_raise_as_before():
    """EP16 decode: a 16-row tile whose plan overflows LDS goes to 32, then 64..."""
    assert _lds_raise_candidates(16, 16, VARIANTS[0]) == (16, 32, 64, 128, 256)
    assert _lds_raise_candidates(64, 64, VARIANTS[0]) == (64, 128, 256)
    assert _lds_raise_candidates(64, 64, VARIANTS[1]) == (64, 128, 256)
    assert _lds_raise_candidates(128, 64, VARIANTS[0]) == (128, 256)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
