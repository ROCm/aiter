# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Opt-in numerical choices for DeepSeek-R1 MXFP4 on gfx1250.

Set AITER_R1_NUMERICS before startup. The operators see no KV-cache dtype.
A caller can request one change at a time, without replacing a tuning table.
"""

import os

import torch

from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime


def _enabled(choice: str) -> bool:
    mode = os.environ.get("AITER_R1_NUMERICS", "default")
    if mode not in ("default", "bf16_route", "dense_sk1"):
        raise ValueError(
            "AITER_R1_NUMERICS must be default, bf16_route or dense_sk1, "
            f"got {mode!r}"
        )
    return mode == choice and get_gfx_runtime() == "gfx1250" and get_cu_num() == 256


def compact_weight_buffers(config, device):
    """Scratch for the EP4 compact plan with the shared expert in the ninth slot."""
    if not _enabled("bf16_route"):
        return None
    geo = config.geometry
    if (
        (geo.world_size, geo.model_dim, geo.inter_dim, geo.experts, geo.topk)
        != (4, 7168, 2048, 260, 9)
        or config.dispatch_wire != "fp4"
        or config.recipe.combine_wires != ("bf16",)
        or config.recipe.post_expert_norm
    ):
        return None
    shape = (geo.max_tokens_per_rank, geo.topk)
    return (
        torch.empty(shape, dtype=torch.bfloat16, device=device),
        torch.empty(shape, dtype=torch.float32, device=device),
    )


def dense_mlp_kernel(m: int, n: int, k: int, name: str) -> str:
    """Use the retuned unsplit tile only for an observed shape and original tile.

    Check the actual M, even for a padded lookup (48 uses the 64 row). The
    smallest shapes come from the FlyDSL fallback, not the tuned table.
    """
    if not _enabled("dense_sk1"):
        return name
    if os.environ.get("AITER_CONFIG_GEMM_A4W4_MXSCALE_BPRESHUFFLE", "").strip():
        return name
    if os.environ.get("AITER_SELECT", "").strip().lower() not in ("", "latency"):
        return name

    from .a4w4_mxscale_bpreshuffle_gemm_gfx1250 import (
        a4w4_kernel_launchable,
        a4w4_kernel_name,
    )

    general = {"compute_bound": False, "m_warp": 1, "n_warp": 4}
    if (n, k) == (7168, 18432) and m in (1, 2, 4, 8, 16, 32, 48, 64):
        # down_proj
        tm = 64 if m >= 48 else max(16, m)
        original = a4w4_kernel_name(
            tm,
            128,
            512,
            **general,
            num_buffers=3 if m < 16 else 4,
            split_k=4,
            cluster_n=2 if tm == 64 else 4,
        )
        if tm == 64:
            tuned = a4w4_kernel_name(64, 64, 1024, compute_bound=False)
        else:
            tuned = a4w4_kernel_name(
                tm,
                128,
                1024,
                **general,
                num_buffers=3 if tm == 32 else 4,
            )
    elif (n, k) == (36864, 7168) and m in (1, 2, 4, 8):
        # gate_up_proj
        original = a4w4_kernel_name(
            16,
            512,
            512,
            **general,
            num_buffers=2,
            split_k=2,
            cluster_n=4,
        )
        tuned = a4w4_kernel_name(16, 128, 512, **general, num_buffers=3)
    else:
        return name
    return (
        tuned if name == original and a4w4_kernel_launchable(tuned, m, n, k) else name
    )
