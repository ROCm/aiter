# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The fused MegaMoE config of a tuned layout named by its shape, for the CPU MegaMoE tests.

A tune belongs to a whole layout (mega_moe_config.TUNED_LAYOUTS: world size, dims, experts and top-k); the tests
name a layout by its (world_size, experts_per_rank, model_dim, inter_dim) shape, the dims select_fused_config
defaults to EP8 DeepSeek-V4-Pro's, and select_tuned_config passes the layout's own top-k.
"""

from aiter.ops.flydsl.kernels.mega_moe import mega_moe_config as cfg

_SHAPE_DEFAULTS = (
    ("world_size", 8),
    ("experts_per_rank", cfg.REFERENCE_EXPERTS_PER_RANK),
    ("model_dim", cfg.V4_MODEL_DIM),
    ("inter_dim", cfg.V4_INTER_DIM),
)
# (world_size, experts_per_rank, model_dim, inter_dim) -> top-k of each tuned layout.
TUNED_TOPK = {
    (world, experts // world, model_dim, inter_dim): topk
    for world, model_dim, inter_dim, experts, topk in cfg.TUNED_LAYOUTS
}


def tuned_topk(**shape) -> int:
    """Top-k of the tuned layout of ``shape`` (select_fused_config's shape keywords)."""
    return TUNED_TOPK[
        tuple(shape.get(key, default) for key, default in _SHAPE_DEFAULTS)
    ]


def select_tuned_config(tokens, mtpr, *, quant="a8w4", **shape):
    """mega_moe_config.select_fused_config of the tuned layout of ``shape``, with its top-k."""
    return cfg.select_fused_config(
        tokens, mtpr, quant=quant, topk=tuned_topk(**shape), **shape
    )
