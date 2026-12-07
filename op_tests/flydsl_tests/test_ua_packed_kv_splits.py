# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU regression lock for the packed BN64 split-KV rule (``_packed_kv_splits``).

Spot values are hand-computed from the rule, not fitted or validated here; a change to the
constants or the rule must update them deliberately.
"""

import pytest

from aiter.ops.flydsl import unified_attention_kernels as K


@pytest.mark.parametrize(
    "max_k,max_q,total_q,seqs",
    [(512, 512, 512, 1), (2048, 2048, 8192, 4), (100, 512, 512, 1)],
)
def test_no_prior_context_is_single_pass(max_k, max_q, total_q, seqs):
    assert K._packed_kv_splits(48, max_k, max_q, total_q, seqs) == 1


def test_decode_rows_are_single_pass():
    assert K._packed_kv_splits(48, 50000, 1, 4, 4) == 1


@pytest.mark.parametrize(
    "num_wgs,max_k,max_q,total_q,seqs,expected",
    [
        # avg_tiles 74.1: x = min(8, 9.3) = 8 (min-tiles cap binds)
        (48, 5000, 512, 512, 1, 8),
        # avg_tiles 171.5: x = min(24, 21.4) = 21.4, log2 4.42 rounds to 16
        (16, 12000, 2048, 2048, 1, 16),
        # avg_tiles 734: x = min(4, 91.7) = 4 (fill target binds)
        (96, 48000, 2048, 8192, 4, 4),
        # avg_tiles 38.9: x = min(1.92, 4.9) = 1.92, log2 0.94 rounds to 2
        (200, 3000, 1024, 2048, 2, 2),
        # x = 48 -> 64, clamped to the S max
        (8, 70000, 8192, 8192, 1, 16),
        # x = 0.96, log2 -0.06 rounds to 1
        (400, 2000, 512, 512, 1, 1),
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
