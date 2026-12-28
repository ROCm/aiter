# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""LoRA products of the routed experts, on the pre-activation gate/up of MoE stage 1.

The route tensors are those of ``aiter.fused_moe.moe_sorting``: ``sorted_token_ids``
packs ``slot << 24 | token`` with token M in a padding row, and each block of
``block_m`` sorted rows has one expert.
"""

import math

import torch

from aiter.ops.triton._triton_kernels.moe.moe_lora import (
    _moe_lora_expand_kernel,
    _moe_lora_shrink_kernel,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.logger import AiterTritonLogger
from aiter.ops.triton.utils.moe_config_utils import get_moe_dispatch

__all__ = ["moe_lora_expand", "moe_lora_shrink", "moe_lora_supported"]

_LOGGER = AiterTritonLogger()

# A Triton dot needs a power of two that is not less than 16.
_RANKS = (16, 32, 64, 128)
_BLOCK_M = (32, 64)


def moe_lora_supported(rank: int) -> tuple[bool, str]:
    """Whether moe_lora_expand and moe_lora_shrink can run on this GPU for this rank.
    The second value is the reason if they cannot."""
    if rank not in _RANKS:
        return False, f"the rank must be one of {_RANKS}, got {rank}"
    if not get_moe_dispatch("MOE-LORA", get_arch(), "triton"):
        return False, f"they have no config for {get_arch()}"
    return True, ""


def _get_config(name: str) -> dict:
    config = get_moe_dispatch("MOE-LORA", get_arch(), "triton").get(name)
    if config is None:
        raise ValueError(f"moe_lora_{name} has no config for {get_arch()}")
    return dict(config)


def _check(tensors: dict, rank: int, block_m: int, width: int, block: int) -> None:
    """Raise ValueError for inputs that the kernels cannot read. tensors maps a name
    to (tensor, shape, dtype)."""
    if rank not in _RANKS:
        raise ValueError(f"the rank must be one of {_RANKS}, got {rank}")
    if block_m not in _BLOCK_M:
        raise ValueError(f"block_m must be one of {_BLOCK_M}, got {block_m}")
    if width == 0 or width % block:
        raise ValueError(f"the width {width} must be a multiple of {block}")
    device = tensors["gate_up"][0].device
    for name, (tensor, shape, dtype) in tensors.items():
        if tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(
                f"{name} must be {dtype} with shape {tuple(shape)}, got "
                f"{tensor.dtype} {tuple(tensor.shape)}"
            )
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if tensor.device != device or device.type != "cuda":
            raise ValueError(f"all tensors must be on one GPU, {name} is not")


def _route_tensors(sorted_token_ids, sorted_expert_ids, num_valid_ids, block_m):
    if num_valid_ids.numel() == 0:
        raise ValueError("num_valid_ids must have at least one element")
    blocks = sorted_expert_ids.numel()
    return {
        "sorted_token_ids": (sorted_token_ids, (blocks * block_m,), torch.int32),
        "sorted_expert_ids": (sorted_expert_ids, (blocks,), torch.int32),
        "num_valid_ids": (num_valid_ids, num_valid_ids.shape, torch.int32),
    }


def moe_lora_expand(
    t: torch.Tensor,
    b: torch.Tensor,
    gate_up: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    block_m: int,
) -> torch.Tensor:
    """
    Computes gate_up[token, slot] += t[token] @ B[expert]^T in place for each route.

    Args:
        t (torch.Tensor): BF16 low-rank input with shape (M, R), scale included.
        b (torch.Tensor): BF16 factors with shape (E, N, R). The N rows have the
            order of the columns of gate_up.
        gate_up (torch.Tensor): BF16 tensor with shape (M, topk, N). Changed in place.
        sorted_token_ids (torch.Tensor): int32 (blocks * block_m,), from moe_sorting.
        sorted_expert_ids (torch.Tensor): int32 (blocks,), an index into b.
        num_valid_ids (torch.Tensor): int32. The first element is the number of
            sorted rows in use.
        block_m (int): Rows in a block of the sort.

    Returns:
        torch.Tensor: gate_up. Rows without a route do not change.

    Limits: gfx950 only. R is 16, 32, 64 or 128. block_m is 32 or 64. N is a multiple
    of 128. All tensors are contiguous. Other inputs raise ValueError.
    """
    (M, topk, N), (E, _, rank) = gate_up.shape, b.shape
    config = _get_config("expand")
    block_n = config["BLOCK_SIZE_N"]
    tensors = {
        "t": (t, (M, rank), torch.bfloat16),
        "b": (b, (E, N, rank), torch.bfloat16),
        "gate_up": (gate_up, gate_up.shape, torch.bfloat16),
        **_route_tensors(sorted_token_ids, sorted_expert_ids, num_valid_ids, block_m),
    }
    _check(tensors, rank, block_m, N, block_n)
    _LOGGER.info("MOE_LORA_EXPAND: b=%s gate_up=%s", tuple(b.shape), (M, topk, N))
    if M == 0:
        return gate_up

    _moe_lora_expand_kernel[(sorted_expert_ids.numel(), N // block_n)](
        t,
        b,
        gate_up,
        sorted_token_ids,
        sorted_expert_ids,
        num_valid_ids,
        M,
        topk,
        N=N,
        RANK=rank,
        BLOCK_M=block_m,
        **config,
    )
    return gate_up


def moe_lora_shrink(
    gate_up: torch.Tensor,
    a: torch.Tensor,
    u: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    sorted_weights: torch.Tensor,
    block_m: int,
    swiglu_limit: float = 0.0,
) -> torch.Tensor:
    """
    Computes u[token, slot] = weight * act(gate_up[token, slot]) @ A[expert]^T for
    each route, with act(gate, up) = silu(min(gate, limit)) * clamp(up, -limit, limit).

    Args:
        gate_up (torch.Tensor): BF16 tensor with shape (M, topk, 2 * inter). Gate and
            up alternate every 16 columns.
        a (torch.Tensor): BF16 factors with shape (E, R, inter).
        u (torch.Tensor): FP32 output with shape (M, topk, R).
        sorted_token_ids, sorted_expert_ids, num_valid_ids, block_m: As in
            moe_lora_expand.
        sorted_weights (torch.Tensor): FP32 weight of each sorted row.
        swiglu_limit (float): Clamp limit. 0 or inf does not clamp.

    Returns:
        torch.Tensor: u. Rows without a route do not change.

    Limits: as moe_lora_expand, with inter a multiple of 128. The activation is
    rounded to BF16 before the product.
    """
    (M, topk, _), (E, rank, inter) = gate_up.shape, a.shape
    config = _get_config("shrink")
    tensors = {
        "gate_up": (gate_up, (M, topk, 2 * inter), torch.bfloat16),
        "a": (a, (E, rank, inter), torch.bfloat16),
        "u": (u, (M, topk, rank), torch.float32),
        **_route_tensors(sorted_token_ids, sorted_expert_ids, num_valid_ids, block_m),
        "sorted_weights": (sorted_weights, sorted_token_ids.shape, torch.float32),
    }
    _check(tensors, rank, block_m, inter, config["BLOCK_SIZE_K"])
    if not swiglu_limit >= 0:
        raise ValueError(f"swiglu_limit must be 0 or more, got {swiglu_limit}")
    _LOGGER.info("MOE_LORA_SHRINK: a=%s gate_up=%s", tuple(a.shape), (M, topk))
    if M == 0:
        return u

    _moe_lora_shrink_kernel[(sorted_expert_ids.numel(),)](
        gate_up,
        a,
        u,
        sorted_token_ids,
        sorted_expert_ids,
        num_valid_ids,
        sorted_weights,
        M,
        topk,
        float(swiglu_limit) or math.inf,
        INTER=inter,
        RANK=rank,
        BLOCK_M=block_m,
        **config,
    )
    return u
