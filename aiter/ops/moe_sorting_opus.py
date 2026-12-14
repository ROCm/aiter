# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import os

import torch

from ..jit.core import compile_ops

MD_NAME = "module_moe_sorting_opus"


@compile_ops("module_moe_sorting_opus", develop=True)
def moe_sorting_opus_get_workspace_size(
    tokens: int,
    num_experts: int,
    topk: int,
    dispatch_policy: int = 0,
    device_id: int = -1,
) -> int: ...


def _ask_workspace_bytes(tokens, num_experts, topk, dispatch_policy, device_id):
    import aiter

    # Through the package attribute, which an AOT dry run replaces.
    return aiter.moe_sorting_opus_get_workspace_size(
        tokens, num_experts, topk, dispatch_policy, device_id
    )


_kept_workspace_bytes = functools.lru_cache(maxsize=4096)(_ask_workspace_bytes)


def moe_sorting_opus_workspace_bytes(
    tokens: int,
    num_experts: int,
    topk: int,
    dispatch_policy: int = 0,
    device_id: int = -1,
) -> int:
    """``moe_sorting_opus_get_workspace_size``, asked once per arguments: host
    arithmetic on them and on the device's arch that costs a full op call.

    An AOT dry run answers the query itself (it launches no sort), so under
    COMPILE_ONLY the size is neither kept nor read from what a real call kept:
    a kept dry-run answer would leave a real sort without its workspace. The
    current device (a negative ``device_id``) is not kept either.
    """
    if device_id < 0 or "COMPILE_ONLY" in os.environ:
        return _ask_workspace_bytes(
            tokens, num_experts, topk, dispatch_policy, device_id
        )
    return _kept_workspace_bytes(tokens, num_experts, topk, dispatch_policy, device_id)


@compile_ops("module_moe_sorting_opus", develop=True)
def moe_sorting_opus_fwd(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    sorted_weights: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    moe_buf: torch.Tensor,
    num_experts: int,
    unit_size: int,
    local_expert_mask: torch.Tensor | None = None,
    num_local_tokens: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
    dispatch_policy: int = 0,
    local_topk_ids: torch.Tensor | None = None,
    m_indices: torch.Tensor | None = None,
    reverse_sorted: torch.Tensor | None = None,
) -> None: ...


@compile_ops("module_moe_sorting_opus", develop=True)
def mxfp4_moe_sort_quant_fwd(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    sorted_weights: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    moe_buf: torch.Tensor,
    activation_quant: torch.Tensor,
    activation_scale_token: torch.Tensor,
    num_experts: int,
    num_local_tokens: torch.Tensor | None = None,
) -> None:
    """Fused route sort + compact MXFP4 activation quantization.

    gfx950 only, ``model_dim=4096``, ``block_m=32``, ``M`` in ``[1, 128]``.
    ``(num_experts, topk)`` must be one of ``(512, 10)`` or ``(513, 11)``
    -- the expert histogram is a kernel template parameter.
    ``num_local_tokens``: as for ``moe_sorting_opus_fwd`` -- only that many
    leading rows are sorted and quantized; ``moe_buf`` is zeroed whole.
    """
