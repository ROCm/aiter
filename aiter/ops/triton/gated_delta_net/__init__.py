# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Adapted from flash-linear-attention: Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

"""
Gated Delta Net Operations (Forward Only).

This module provides high-level Triton implementations for gated delta rule.
"""

from aiter.ops.triton._triton_kernels.gated_delta_net.utils import (
    GatedDeltaRulePrefillMetadata,
    build_gated_delta_rule_prefill_metadata,
)
from aiter.ops.triton.gated_delta_net.causal_conv1d_decode import (
    causal_conv1d_update_split_qkv,
)
from aiter.ops.triton.gated_delta_net.causal_conv1d_prefill import (
    causal_conv1d_split_qkv_triton_fn,
    causal_conv1d_split_qkv_triton_tile_fn,
)
from aiter.ops.triton.gated_delta_net.fused_gdn_decode_qkvz import (
    fused_gdn_decode_qkvz,
    fused_gdn_decode_qkvz_supported,
)
from aiter.ops.triton.gated_delta_net.fused_gdn_prefill_qkvz import (
    fused_gdn_prefill_qkvz,
    fused_gdn_prefill_qkvz_supported,
)
from aiter.ops.triton.gated_delta_net.fused_rearrange_sigmoid_gdr import (
    fused_rearrange_sigmoid_gated_delta_rule,
)
from aiter.ops.triton.gated_delta_net.gated_delta_product import (
    GatedDeltaProductPrefillPlan,
    build_gated_delta_product_prefill_plan,
    gated_delta_product_prefill,
    gated_delta_product_prefill_supported,
)
from aiter.ops.triton.gated_delta_net.gated_delta_rule import (
    chunk_gated_delta_rule,
    chunk_gated_delta_rule_opt,
    chunk_gated_delta_rule_opt_vk,
    fused_recurrent_gated_delta_rule,
)

__all__ = [
    "GatedDeltaProductPrefillPlan",
    "GatedDeltaRulePrefillMetadata",
    "build_gated_delta_product_prefill_plan",
    "build_gated_delta_rule_prefill_metadata",
    "causal_conv1d_split_qkv_triton_fn",
    "causal_conv1d_split_qkv_triton_tile_fn",
    "causal_conv1d_update_split_qkv",
    "chunk_gated_delta_rule",
    "chunk_gated_delta_rule_opt",
    "chunk_gated_delta_rule_opt_vk",
    "fused_gdn_decode_qkvz",
    "fused_gdn_decode_qkvz_supported",
    "fused_gdn_prefill_qkvz",
    "fused_gdn_prefill_qkvz_supported",
    "fused_rearrange_sigmoid_gated_delta_rule",
    "fused_recurrent_gated_delta_rule",
    "gated_delta_product_prefill",
    "gated_delta_product_prefill_supported",
]
