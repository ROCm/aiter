# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from types import SimpleNamespace

import torch

from aiter.ops.triton.utils import unified_attention_utils as config_utils


def _mimo_decode_params(*, sliding_window: int):
    return SimpleNamespace(
        head_size=192,
        head_size_v=128,
        max_seqlen_q=1,
        max_seqlen_k=60000,
        sliding_window=sliding_window,
        shuffled_kv_cache=False,
        q_dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        block_size=1,
        num_sms=304,
        num_2d_prgms=16,
        num_queries_per_kv=16,
    )


def _packaged_leaf(op: str, key: str, params):
    table, _, _ = config_utils._load(op, "triton", "gfx950")
    config = config_utils.compute_tile_params(dict(table[key]), params.block_size)
    return config_utils.compute_segment_params(config, params)


def test_gfx950_mimo_decode_configs():
    sliding = _mimo_decode_params(sliding_window=128)
    full = _mimo_decode_params(sliding_window=0)

    for op, key, params in (
        ("attn_2d", "D_LEQ_192.Q_LEQ_1.SW", sliding),
        ("attn_3d", "D_LEQ_192", full),
        ("kv_split", "D_LEQ_192", full),
    ):
        assert config_utils.get_unified_attention_config(
            op, params, backend="triton", arch="gfx950"
        ) == _packaged_leaf(op, key, params)
