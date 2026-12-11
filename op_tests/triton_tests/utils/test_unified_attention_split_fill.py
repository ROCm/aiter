# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU-side checks for the gfx950 Gluon KV-split decision on FP8 prefill."""

from types import SimpleNamespace

import pytest
import torch

from aiter.ops.triton.utils import unified_attention_utils as config_utils

FP8 = config_utils.e4m3_dtype


def _params(prgms, dtype=FP8, head_size=128):
    return SimpleNamespace(
        head_size=head_size,
        head_size_v=head_size,
        max_seqlen_q=8192,
        max_seqlen_k=65536,
        sliding_window=0,
        shuffled_kv_cache=False,
        q_dtype=dtype,
        kv_cache_dtype=dtype,
        block_size=64,
        num_seqs=1,
        num_queries_per_kv=8,
        num_2d_prgms=prgms,
        num_sms=256,
    )


def _segments(params):
    return config_utils.get_unified_attention_config(
        "kv_split", params, backend="gluon", arch="gfx950"
    )["NUM_SEGMENTS"]


# 256 CUs x 4 segments: a 1024-program budget. Splitting pays at 641
# programs (5120 tokens) and loses from 673 (5376 tokens) on MI355X.
@pytest.mark.parametrize(
    "prgms,segments",
    [(521, 2), (641, 2), (673, 1), (769, 1), (1021, 1), (1025, 1)],
)
def test_fp8_prefill_split_needs_fill(prgms, segments):
    assert _segments(_params(prgms)) == segments


def test_other_rows_keep_rounded_share():
    # bf16 head 128: 256 CUs x 2, one program short of the budget still splits
    assert _segments(_params(511, dtype=torch.bfloat16)) == 2
    # fp8 head 64 has its own row without the floor
    assert _segments(_params(1021, head_size=64)) == 2


def test_min_fill_defaults_off():
    config = {
        "SEGMENTS_PER_CU": 4,
        "SPLIT_MIN_TILES": 63,
        "SPLIT_MIN_SHARE": 2,
        "SEGMENT_TILE_MIN": 64,
        "SEGMENT_TILE_MAX": 64,
        "MAX_SEGMENTS": 128,
    }
    params = _params(1021)
    assert (
        config_utils.compute_segment_params(dict(config), params)["NUM_SEGMENTS"] == 2
    )
    config["SPLIT_MIN_FILL"] = 1.55
    assert (
        config_utils.compute_segment_params(dict(config), params)["NUM_SEGMENTS"] == 1
    )
