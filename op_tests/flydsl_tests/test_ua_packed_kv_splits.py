# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU regression lock for the packed BN64 split-KV rule (``_packed_kv_splits``).

Spot values are hand-computed from the rule, not fitted or validated here; a change to the
constants or the rule must update them deliberately.
"""

import types

import pytest
import torch

from aiter.ops import unified_attention as UA
from aiter.ops.flydsl import unified_attention_kernels as K


def test_decode_rows_are_single_pass():
    assert K._packed_kv_splits(48, 50000, 1, 4, 4) == 1


@pytest.mark.parametrize(
    "num_wgs,max_k,max_q,total_q,seqs,expected",
    [
        # tiles 78.1: x = min(10.67, 6.51) = 6.51, log2 2.70 + 0.35 floors to 3
        (48, 5000, 512, 512, 1, 8),
        # tiles 187.5: x = min(32, 15.6) = 15.6, log2 3.97 + 0.35 floors to 4
        (16, 12000, 2048, 2048, 1, 16),
        # tiles 750: x = min(5.33, 62.5) = 5.33 (fill target binds), log2 2.41 + 0.35 floors to 2
        (96, 48000, 2048, 8192, 4, 4),
        # tiles 46.9: x = min(2.56, 3.91) = 2.56, log2 1.36 + 0.35 floors to 1
        (200, 3000, 1024, 2048, 2, 2),
        # tiles 1094: x = min(64, 91.1) = 64 -> 2**6, clamped to the S max
        (8, 70000, 8192, 8192, 1, 16),
        # tiles 31.25: x = min(1.28, 2.60) = 1.28, log2 0.36 + 0.35 floors to 0
        (400, 2000, 512, 512, 1, 1),
        # prefill, tiles 78.1: x = min(4.27, 6.51) = 4.27, log2 2.09 + 0.35 floors to 2
        (120, 5000, 5000, 5000, 1, 4),
    ],
)
def test_split_spot_values(num_wgs, max_k, max_q, total_q, seqs, expected):
    assert K._packed_kv_splits(num_wgs, max_k, max_q, total_q, seqs) == expected


@pytest.mark.parametrize(
    "splits,total_q,heads,head_dim,expected",
    [
        # 528 B rows at head_dim 256: limit is 2**32 // 528 = 8,134,407 rows
        (16, 24000, 24, 256, 8),  # s=16: 9.22M rows over; s=8: 4.61M
        (16, 48000, 24, 256, 4),  # s=8: 9.22M rows over; s=4: 4.61M
        (16, 48000, 16, 256, 8),  # s=8: 6.14M rows
        (8, 512, 24, 256, 8),  # 98K rows, no cap
        (2, 10**7, 64, 256, 1),  # s=2: 1.28e9 rows over
    ],
)
def test_cap_splits_for_workspace(splits, total_q, heads, head_dim, expected):
    assert K._cap_splits_for_workspace(splits, total_q, heads, head_dim) == expected


class _FakeQ:
    """Host-only stand-in for the q fields _flydsl_auto_worthwhile reads."""

    is_cuda = True
    dtype = torch.float8_e4m3fn
    device = types.SimpleNamespace(index=0)

    def __init__(self, shape):
        self.shape = shape

    def dim(self):
        return 3


@pytest.mark.parametrize("head_size,expected", [(256, True), (128, False)])
def test_low_occupancy_decline_skips_head_256(monkeypatch, head_size, expected):
    # G=4 (a packed group), T=512, Hkv=1: wgs = 4 < 2 * num_cu, so the rule applies.
    monkeypatch.setattr(UA, "_device_info", lambda index: ("gfx950", 256))
    q = _FakeQ((512, 4, head_size))
    k = types.SimpleNamespace(dim=lambda: 4, shape=(8, 16, 1, head_size))
    seqused_k = None  # not read by the router any more
    assert UA._flydsl_auto_worthwhile(q, k, True, 512, seqused_k) is expected
