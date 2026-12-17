# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Baseline gfx9 FP8 two-stage MoE kernels."""

from .gemm1 import compile_moe_gemm1
from .gemm2 import compile_moe_gemm2
from .moe_reduce import sorted_sum
from .quant import (
    absmax_workgroups,
    flydsl_absmax,
    flydsl_quant_per_tensor,
)

__all__ = [
    "absmax_workgroups",
    "compile_gemm",
    "compile_moe_gemm1",
    "compile_moe_gemm2",
    "flydsl_absmax",
    "flydsl_quant_per_tensor",
    "sorted_sum",
]


def compile_gemm(
    N,
    K,
    weight_dtype,
    weight_quant_type,
    TOPK,
    BLOCK_TILE_SIZE_M,
    BLOCK_TILE_SIZE_N,
    stage="gateup",
    alg="splitk",
    E=None,
    USE_ATOMIC_WRITE=True,
    act_quant_type=None,
    tile_k=None,
    activation="silu",
    swiglu_limit=None,
    down_path="default",
    down_output_padding_bytes=0,
    fused_down_clear=False,
    has_num_local_tokens=False,
    mul_routed_weight=False,
    fuse_quant=False,
    down_n_split=1,
    atomic_output=False,
    atomic_after_loads=False,
    weight_nt=False,
    batch1_splitk_down=False,
    wide_output_offsets=False,
    inter_valid=None,
):
    # inter_valid < inter_dim: the weights end in a padded intermediate tail
    # that Gate/Up does not compute and Down does not read.
    if stage == "gateup":
        if down_path != "default" or down_output_padding_bytes != 0 or atomic_output:
            raise ValueError("Down-specific options cannot be used for Gate/Up")
        return compile_moe_gemm1(
            N=N,
            K=K,
            weight_dtype=weight_dtype,
            weight_quant_type=weight_quant_type,
            TOPK=TOPK,
            BLOCK_TILE_SIZE_M=BLOCK_TILE_SIZE_M,
            BLOCK_TILE_SIZE_N=BLOCK_TILE_SIZE_N,
            alg=alg,
            E=E,
            act_quant_type=act_quant_type,
            tile_k=tile_k,
            activation=activation,
            swiglu_limit=swiglu_limit,
            fused_down_clear=fused_down_clear,
            has_num_local_tokens=has_num_local_tokens,
            mul_routed_weight=mul_routed_weight,
            fuse_quant=fuse_quant,
            weight_nt=weight_nt,
            N_VALID=None if inter_valid is None else 2 * inter_valid,
        )
    if batch1_splitk_down and stage != "down":
        raise ValueError("batch1_splitk_down is a Down option")
    if mul_routed_weight:
        raise ValueError("mul_routed_weight is a Gate/Up option")
    return compile_moe_gemm2(
        N=N,
        K=K,
        weight_dtype=weight_dtype,
        weight_quant_type=weight_quant_type,
        TOPK=TOPK,
        BLOCK_TILE_SIZE_M=BLOCK_TILE_SIZE_M,
        BLOCK_TILE_SIZE_N=BLOCK_TILE_SIZE_N,
        alg=alg,
        E=E,
        USE_ATOMIC_WRITE=USE_ATOMIC_WRITE,
        act_quant_type=act_quant_type,
        tile_k=tile_k,
        activation=activation,
        swiglu_limit=swiglu_limit,
        down_path=down_path,
        down_output_padding_bytes=down_output_padding_bytes,
        has_num_local_tokens=has_num_local_tokens,
        down_n_split=down_n_split,
        atomic_output=atomic_output,
        atomic_after_loads=atomic_after_loads,
        weight_nt=weight_nt,
        batch1_splitk_down=batch1_splitk_down,
        wide_output_offsets=wide_output_offsets,
        K_VALID=inter_valid,
    )
