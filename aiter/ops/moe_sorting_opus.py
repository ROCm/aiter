# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools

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

    An AOT dry run answers the query itself (it launches no sort), so
    ``aiter.aot.flydsl.dry_run`` clears what is kept on entry and exit: a kept
    dry-run answer would leave a real sort without its workspace. The current
    device (a negative ``device_id``) is not kept.
    """
    if device_id < 0:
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
    shared_expert_ids: torch.Tensor | None = None,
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


@compile_ops("module_moe_sorting_opus", develop=True)
def fp8_1x128_moe_sort_quant_fwd(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    sorted_weights: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    moe_buf: torch.Tensor,
    activation_quant: torch.Tensor,
    activation_scale: torch.Tensor,
    num_experts: int,
    block_m: int,
    num_local_tokens: torch.Tensor | None = None,
) -> None:
    """Fused route sort + fp8 per-1x128 activation quantization (one launch).

    gfx950 only; ``(num_experts, topk, model_dim, block_m)`` must be
    ``(512, 10, 2560, 16)`` and ``M`` in ``[1, 320]``. The outputs are
    bit-identical to ``moe_sorting_opus_fwd`` followed by
    ``get_hip_quant(QuantType.per_1x128)``: the routes are placed in token order,
    the pad entries name token ``M``, ``num_valid_ids = [padded routes, local
    tokens]``, the first ``num_local_tokens`` rows of ``moe_buf`` are zeroed and
    only those rows are quantized (fp32 scales ``[M, model_dim // 128]``). A token
    that names one expert in several slots keeps one route, as the Opus sort does;
    which of those slots is kept is not fixed. ``moe_buf`` (empty, or 16-byte
    aligned) must not overlap ``hidden_states``.
    """
