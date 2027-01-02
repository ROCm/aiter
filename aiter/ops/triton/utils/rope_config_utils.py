# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import os

from aiter.ops.triton.utils.config_utils import (
    USE_LRU_CACHE,
    load_config_json,
    resolve_config_dir,
    select_leq_config,
)


@functools.lru_cache(maxsize=1 if USE_LRU_CACHE else 0)
def _load_q_rope_mxfp4_configs():
    directory = resolve_config_dir("fusions", "Q_ROPE_MXFP4_QUANT")
    return load_config_json(os.path.join(directory, "DEFAULT.json"), required=False)


def get_q_rope_mxfp4_config(num_tokens):
    """Return the token bucket for the query projection."""
    configs = _load_q_rope_mxfp4_configs()
    if configs is None:
        return {}
    return select_leq_config(configs, num_tokens, prefix="M_LEQ_")
