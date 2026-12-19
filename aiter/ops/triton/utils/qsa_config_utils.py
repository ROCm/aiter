# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Shape dispatch for BF16 sparse paged GQA."""

from functools import lru_cache

from aiter.ops.triton.utils.config_utils import (
    load_config_json,
    resolve_config_dir,
    select_leq_config,
)


@lru_cache(maxsize=1024)
def get_qsa_gqa_config(rows, query_heads, kv_heads, head_dim, topk, page_size):
    """Return a measured BF16 tile, or None for an unmeasured shape."""
    folder = resolve_config_dir("attention", "QSA", backend="triton")
    config = load_config_json(f"{folder}/QSA-GQA-BF16.json", required=False)
    if config is None or (
        rows > config["max_rows"]
        or head_dim != config["head_dim"]
        or topk != config["topk"]
        or page_size not in config["page_sizes"]
        or [query_heads, kv_heads] not in config["head_layouts"]
    ):
        return None
    # Each KV head adds one grid work item per query row.
    return select_leq_config(config["tiles"], rows * kv_heads)
