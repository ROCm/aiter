"""
* Copyright (C) Advanced Micro Devices, Inc. All rights reserved.
* Copyright (C) 2024-2026, The vLLM team.
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*      http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
"""

from typing import Any

import torch
import torch.distributed

from . import ar_rms_quant
from .parallel_state import (
    get_custom_group,
    get_dp_group,
    get_ep_group,
    get_pp_group,
    get_tp_group,
    has_custom_group,
)


def _assert_no_custom_group(op_name: str):
    assert not has_custom_group(), (
        f"custom_group_config is set — use custom_all_reduce() instead of "
        f"{op_name}()"
    )


def _assert_has_custom_group():
    assert has_custom_group(), (
        "custom_group_config is not set — use tensor_model_parallel_all_reduce() "
        "or other standard parallel group operations instead of custom_all_reduce()"
    )


# ============================================================
# Tensor Model Parallel (TP) communication operations
# ============================================================


def tensor_model_parallel_all_reduce(
    input_: torch.Tensor,
    use_new: bool = True,
    open_fp8_quant: bool = False,
    prefill_support: bool = False,
) -> torch.Tensor:
    """All-reduce the input tensor across model parallel group."""
    _assert_no_custom_group("tensor_model_parallel_all_reduce")
    return get_tp_group().all_reduce(input_, use_new, open_fp8_quant, prefill_support)


def tensor_model_parallel_all_reduce_add(
    input_: torch.Tensor,
    other: torch.Tensor,
    use_new: bool = True,
    open_fp8_quant: bool = False,
    prefill_support: bool = False,
) -> torch.Tensor:
    """All-reduce input_ + other across the model parallel group: the sum over
    ranks of each rank's input_ + other, with the add fused into the all-reduce
    where the device communicator can."""
    _assert_no_custom_group("tensor_model_parallel_all_reduce_add")
    return get_tp_group().all_reduce_add(
        input_, other, use_new, open_fp8_quant, prefill_support
    )


def tensor_model_parallel_fused_allreduce_rmsnorm(
    input_: torch.Tensor,
    residual_inp_: torch.Tensor,
    weight_: torch.Tensor,
    eps: float,
    prefill_support: bool = False,
    x_pad_to_multiple: int = 0,
    gemma_norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    _assert_no_custom_group("tensor_model_parallel_fused_allreduce_rmsnorm")
    return get_tp_group().fused_allreduce_rmsnorm(
        input_,
        residual_inp_,
        weight_,
        eps,
        prefill_support,
        x_pad_to_multiple=x_pad_to_multiple,
        gemma_norm=gemma_norm,
    )


def tensor_model_parallel_fused_allreduce_rmsnorm_quant(
    input_: torch.Tensor,
    residual_inp_: torch.Tensor,
    weight_: torch.Tensor,
    eps: float,
    prefill_support: bool = False,
    quant_type: Any = "per_token",
    group_size: int = 128,
    emit_bf16: bool = False,
    transpose_scale: bool = False,
    gemma_norm: bool = False,
    hadamard_rotate: bool = False,
    quant_dtype: torch.dtype | None = None,
):
    """Fused tensor-parallel all-reduce + RMSNorm + quantization.

    The epilogue is the pair (``quant_type``, ``quant_dtype``): ``quant_type``
    is the quant block, a ``QuantType`` or its name, and ``quant_dtype`` the
    element type (``aiter.dtypes.fp8`` or ``fp4x2``):

    - ``per_Token`` / ``"per_token"`` with FP8: one fp32 scale per token;
    - ``per_1x128`` / ``"per_group"`` with FP8: one fp32 scale per ``group_size``
      values;
    - ``per_1x32`` with FP4 (MXFP4) or FP8 (MXFP8): one E8M0 scale per 32
      values, row-major ``(tokens, hidden // 32)``.

    ``quant_dtype=None`` keeps what ``quant_type`` meant before it: FP4 for
    ``per_1x32``, FP8 otherwise. A format name gives both: ``"mxfp4"``,
    ``"mxfp8"``, ``"fp8"`` (per-token). Other pairs raise ``ValueError``.

    ``group_size`` is the per-group quantization block size (per-group only).

    ``transpose_scale`` (per-group only) writes the per-group scale in
    column-major layout ``(num_groups, M)`` viewed as ``(M, num_groups)``,
    matching what ``gemm_a8w8_blockscale_preshuffle`` expects.

    ``gemma_norm`` normalizes with ``x * (1 + w)`` from the raw ``weight_``.

    ``hadamard_rotate`` (MXFP4 only) quantizes the normed output rotated per
    32-element group, as ``per_1x32_f4_quant_hip(..., hadamard_rotate=True)``
    does; the bf16 side output stays unrotated.
    """
    _assert_no_custom_group("tensor_model_parallel_fused_allreduce_rmsnorm_quant")

    # Enum -> string up front (trace-safe) so downstream string guards match
    # under torch.compile instead of falling to the untraced pybind path.
    quant_type = ar_rms_quant.canonical_quant_type(quant_type, quant_dtype)
    if hadamard_rotate and quant_type != "mxfp4":
        raise ValueError("hadamard_rotate is MXFP4-only")

    # Per-group has its own traceable torch.library method; the generic path would
    # hit raw pybind and graph-break.
    if ar_rms_quant.is_per_group_quant(quant_type):
        return get_tp_group().fused_allreduce_rmsnorm_quant_per_group(
            input_,
            residual_inp_,
            weight_,
            eps,
            group_size=group_size,
            prefill_support=prefill_support,
            emit_bf16=emit_bf16,
            transpose_scale=transpose_scale,
            gemma_norm=gemma_norm,
        )

    return get_tp_group().fused_allreduce_rmsnorm_quant(
        input_,
        residual_inp_,
        weight_,
        eps,
        prefill_support,
        quant_type=quant_type,
        group_size=group_size,
        emit_bf16=emit_bf16,
        transpose_scale=transpose_scale,
        gemma_norm=gemma_norm,
        hadamard_rotate=hadamard_rotate,
    )


def tensor_model_parallel_fused_allreduce_rmsnorm_mxfp4_quant(
    input_: torch.Tensor,
    residual_inp_: torch.Tensor,
    weight_: torch.Tensor,
    eps: float,
    prefill_support: bool = False,
    emit_bf16: bool = False,
    gemma_norm: bool = False,
    hadamard_rotate: bool = False,
):
    return tensor_model_parallel_fused_allreduce_rmsnorm_quant(
        input_,
        residual_inp_,
        weight_,
        eps,
        prefill_support,
        quant_type="mxfp4",
        emit_bf16=emit_bf16,
        gemma_norm=gemma_norm,
        hadamard_rotate=hadamard_rotate,
    )


def tensor_model_parallel_fused_qknorm_allreduce(
    qkv_in: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    eps: float,
):
    return get_tp_group().fused_qknorm_allreduce(
        qkv_in,
        q_w,
        k_w,
        eps,
    )


def tensor_model_parallel_fused_qknorm_allreduce_rope(
    qkv_in: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    position_ids: torch.Tensor,
    head_dim: int,
    rotary_dim: int,
    eps: float,
):
    return get_tp_group().fused_qknorm_allreduce_rope(
        qkv_in,
        q_w,
        k_w,
        cos_sin_cache,
        position_ids,
        head_dim,
        rotary_dim,
        eps,
    )


def tensor_model_parallel_custom_all_gather(input_: torch.Tensor) -> torch.Tensor:
    """The TP group's custom all-gather; raises where it has no kernel (see
    `GroupCoordinator.custom_all_gather`)."""
    _assert_no_custom_group("tensor_model_parallel_custom_all_gather")
    return get_tp_group().custom_all_gather(input_)


def tensor_model_parallel_reduce_scatter(
    input_: torch.Tensor,
    use_custom: bool = True,
    dim: int = 0,
) -> torch.Tensor:
    _assert_no_custom_group("tensor_model_parallel_reduce_scatter")
    return get_tp_group().reduce_scatter_tensor(input_, use_custom, dim)


def tensor_model_parallel_all_gather(
    input_: torch.Tensor,
    use_custom: bool = False,
    dim: int = -1,
) -> torch.Tensor:
    """All-gather the input tensor across model parallel group."""
    _assert_no_custom_group("tensor_model_parallel_all_gather")
    return get_tp_group().all_gather(input_, use_custom, dim)


def tensor_model_parallel_all_to_all(
    input_: torch.Tensor,
    scatter_dim: int = 0,
    gather_dim: int = -1,
    scales: torch.Tensor | None = None,
    use_custom: bool = True,
    registered: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """All-to-all across the model parallel group: split `input_` into
    world_size equal chunks along `scatter_dim`, send chunk j to rank j and
    concatenate the chunks received from ranks 0..W-1 along `gather_dim`.
    See `GroupCoordinator.all_to_all`."""
    _assert_no_custom_group("tensor_model_parallel_all_to_all")
    return get_tp_group().all_to_all(
        input_, scatter_dim, gather_dim, scales, use_custom, registered
    )


def tensor_model_parallel_gather(
    input_: torch.Tensor, dst: int = 0, dim: int = -1
) -> torch.Tensor | None:
    """Gather the input tensor across model parallel group."""
    _assert_no_custom_group("tensor_model_parallel_gather")
    return get_tp_group().gather(input_, dst, dim)


def broadcast_tensor_dict(
    tensor_dict: dict[Any, torch.Tensor | Any] | None = None, src: int = 0
):
    _assert_no_custom_group("broadcast_tensor_dict")
    if not torch.distributed.is_initialized():
        return tensor_dict
    return get_tp_group().broadcast_tensor_dict(tensor_dict, src)


# ============================================================
# Expert Parallel (EP) communication operations
# ============================================================


def expert_parallel_all_reduce(
    input_: torch.Tensor, use_new: bool = True, open_fp8_quant: bool = False
) -> torch.Tensor:
    """All-reduce the input tensor across expert parallel group."""
    _assert_no_custom_group("expert_parallel_all_reduce")
    return get_ep_group().all_reduce(input_, use_new, open_fp8_quant)


def expert_parallel_all_gather(
    input_: torch.Tensor, use_custom: bool = False, dim: int = -1
) -> torch.Tensor:
    """All-gather the input tensor across expert parallel group."""
    _assert_no_custom_group("expert_parallel_all_gather")
    return get_ep_group().all_gather(input_, use_custom, dim)


def expert_parallel_all_to_all(
    input_: torch.Tensor,
    scatter_dim: int = 0,
    gather_dim: int = -1,
    scales: torch.Tensor | None = None,
    use_custom: bool = True,
    registered: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """All-to-all across the expert parallel group (tensor contract in
    `GroupCoordinator.all_to_all`)."""
    _assert_no_custom_group("expert_parallel_all_to_all")
    return get_ep_group().all_to_all(
        input_, scatter_dim, gather_dim, scales, use_custom, registered
    )


def expert_parallel_reduce_scatter(
    input_: torch.Tensor, use_custom: bool = True, dim: int = 0
) -> torch.Tensor:
    """Reduce-scatter the input tensor across expert parallel group."""
    _assert_no_custom_group("expert_parallel_reduce_scatter")
    return get_ep_group().reduce_scatter_tensor(input_, use_custom, dim)


def expert_parallel_gather(
    input_: torch.Tensor, dst: int = 0, dim: int = -1
) -> torch.Tensor | None:
    """Gather the input tensor across expert parallel group."""
    _assert_no_custom_group("expert_parallel_gather")
    return get_ep_group().gather(input_, dst, dim)


def expert_parallel_broadcast(input_: torch.Tensor, src: int = 0) -> torch.Tensor:
    """Broadcast the input tensor across expert parallel group."""
    _assert_no_custom_group("expert_parallel_broadcast")
    return get_ep_group().broadcast(input_, src)


def expert_parallel_broadcast_tensor_dict(
    tensor_dict: dict[Any, torch.Tensor | Any] | None = None, src: int = 0
):
    """Broadcast a tensor dict across expert parallel group."""
    _assert_no_custom_group("expert_parallel_broadcast_tensor_dict")
    if not torch.distributed.is_initialized():
        return tensor_dict
    return get_ep_group().broadcast_tensor_dict(tensor_dict, src)


# ============================================================
# Data Parallel (DP) communication operations
# ============================================================


def data_parallel_all_reduce(
    input_: torch.Tensor, use_new: bool = True, open_fp8_quant: bool = False
) -> torch.Tensor:
    """All-reduce the input tensor across data parallel group."""
    _assert_no_custom_group("data_parallel_all_reduce")
    return get_dp_group().all_reduce(input_, use_new, open_fp8_quant)


def data_parallel_all_gather(
    input_: torch.Tensor, use_custom: bool = False, dim: int = -1
) -> torch.Tensor:
    """All-gather the input tensor across data parallel group."""
    _assert_no_custom_group("data_parallel_all_gather")
    return get_dp_group().all_gather(input_, use_custom, dim)


def data_parallel_reduce_scatter(
    input_: torch.Tensor, use_custom: bool = True, dim: int = 0
) -> torch.Tensor:
    """Reduce-scatter the input tensor across data parallel group."""
    _assert_no_custom_group("data_parallel_reduce_scatter")
    return get_dp_group().reduce_scatter_tensor(input_, use_custom, dim)


def data_parallel_gather(
    input_: torch.Tensor, dst: int = 0, dim: int = -1
) -> torch.Tensor | None:
    """Gather the input tensor across data parallel group."""
    _assert_no_custom_group("data_parallel_gather")
    return get_dp_group().gather(input_, dst, dim)


def data_parallel_broadcast(input_: torch.Tensor, src: int = 0) -> torch.Tensor:
    """Broadcast the input tensor across data parallel group."""
    _assert_no_custom_group("data_parallel_broadcast")
    return get_dp_group().broadcast(input_, src)


def data_parallel_broadcast_tensor_dict(
    tensor_dict: dict[Any, torch.Tensor | Any] | None = None, src: int = 0
):
    """Broadcast a tensor dict across data parallel group."""
    _assert_no_custom_group("data_parallel_broadcast_tensor_dict")
    if not torch.distributed.is_initialized():
        return tensor_dict
    return get_dp_group().broadcast_tensor_dict(tensor_dict, src)


# ============================================================
# Pipeline Model Parallel (PP) communication operations
# ============================================================


def pipeline_model_parallel_all_reduce(
    input_: torch.Tensor, use_new: bool = True, open_fp8_quant: bool = False
) -> torch.Tensor:
    """All-reduce the input tensor across pipeline parallel group."""
    _assert_no_custom_group("pipeline_model_parallel_all_reduce")
    return get_pp_group().all_reduce(input_, use_new, open_fp8_quant)


def pipeline_model_parallel_all_gather(
    input_: torch.Tensor, use_custom: bool = False, dim: int = -1
) -> torch.Tensor:
    """All-gather the input tensor across pipeline parallel group."""
    _assert_no_custom_group("pipeline_model_parallel_all_gather")
    return get_pp_group().all_gather(input_, use_custom, dim)


def pipeline_model_parallel_broadcast(
    input_: torch.Tensor, src: int = 0
) -> torch.Tensor:
    """Broadcast the input tensor across pipeline parallel group."""
    _assert_no_custom_group("pipeline_model_parallel_broadcast")
    return get_pp_group().broadcast(input_, src)


def pipeline_model_parallel_send(input_: torch.Tensor, dst: int | None = None) -> None:
    """Send a tensor to the next stage in the pipeline."""
    _assert_no_custom_group("pipeline_model_parallel_send")
    get_pp_group().send(input_, dst)


def pipeline_model_parallel_recv(
    size: torch.Size, dtype: torch.dtype, src: int | None = None
) -> torch.Tensor:
    """Receive a tensor from the previous stage in the pipeline."""
    _assert_no_custom_group("pipeline_model_parallel_recv")
    return get_pp_group().recv(size, dtype, src)


def pipeline_model_parallel_broadcast_tensor_dict(
    tensor_dict: dict[Any, torch.Tensor | Any] | None = None, src: int = 0
):
    """Broadcast a tensor dict across pipeline parallel group."""
    _assert_no_custom_group("pipeline_model_parallel_broadcast_tensor_dict")
    if not torch.distributed.is_initialized():
        return tensor_dict
    return get_pp_group().broadcast_tensor_dict(tensor_dict, src)


# ============================================================
# Custom group communication operations
# ============================================================


def custom_all_reduce(
    input_: torch.Tensor,
    use_new: bool = True,
    open_fp8_quant: bool = False,
    group: str | None = None,
) -> torch.Tensor:
    """All-reduce the input tensor across the user-specified custom group.

    Args:
        group: Name of the custom group. When only one custom group is
            initialized this can be omitted. When multiple groups exist,
            pass the group name to select which one to use.
    """
    _assert_has_custom_group()
    return get_custom_group(group).all_reduce(input_, use_new, open_fp8_quant)


def custom_all_gather(
    input_: torch.Tensor,
    use_custom: bool = True,
    dim: int = 0,
    group: str | None = None,
) -> torch.Tensor:
    """All-gather the input tensor across the user-specified custom group.

    Args:
        group: Name of the custom group. When only one custom group is
            initialized this can be omitted. When multiple groups exist,
            pass the group name to select which one to use.
    """
    _assert_has_custom_group()
    return get_custom_group(group).all_gather(input_, use_custom, dim)


def custom_reduce_scatter(
    input_: torch.Tensor,
    use_custom: bool = True,
    dim: int = 0,
    group: str | None = None,
) -> torch.Tensor:
    """Reduce-scatter the input tensor across the user-specified custom group.

    Args:
        group: Name of the custom group. When only one custom group is
            initialized this can be omitted. When multiple groups exist,
            pass the group name to select which one to use.
    """
    _assert_has_custom_group()
    return get_custom_group(group).reduce_scatter_tensor(input_, use_custom, dim)


def custom_all_to_all(
    input_: torch.Tensor,
    scatter_dim: int = 0,
    gather_dim: int = -1,
    scales: torch.Tensor | None = None,
    use_custom: bool = True,
    registered: bool = False,
    group: str | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """All-to-all across the user-specified custom group (tensor contract in
    `GroupCoordinator.all_to_all`).

    Args:
        group: Name of the custom group. When only one custom group is
            initialized this can be omitted. When multiple groups exist,
            pass the group name to select which one to use.
    """
    _assert_has_custom_group()
    return get_custom_group(group).all_to_all(
        input_, scatter_dim, gather_dim, scales, use_custom, registered
    )


# ---- sequence-parallel residual (prefill sizes; gfx1250 ar2s_rms_ex) ----
# The residual stream returned by these lives on each rank's owner rows only once the input is at
# prefill size (>= the ar2s floor, 32 MiB): feed it only to these ops. Below that they are the
# replicated ops (whole residual). The normed outputs are whole and bit-identical either way.
def tensor_model_parallel_sp_fused_allreduce_rmsnorm(
    input_: torch.Tensor,
    residual_inp_: torch.Tensor,
    weight_: torch.Tensor,
    eps: float,
    gemma_norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    return get_tp_group().sp_fused_allreduce_rmsnorm(
        input_, residual_inp_, weight_, eps, gemma_norm
    )


def tensor_model_parallel_sp_fused_allreduce_rmsnorm_mxfp8_quant(
    input_: torch.Tensor,
    residual_inp_: torch.Tensor,
    weight_: torch.Tensor,
    eps: float,
    gemma_norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(E4M3 out, residual_out, row-major E8M0 scale [rows, hidden // 32])."""
    return get_tp_group().sp_fused_allreduce_rmsnorm_mxfp8_quant(
        input_, residual_inp_, weight_, eps, gemma_norm
    )


def tensor_model_parallel_sp_allreduce_add_residual(
    input_: torch.Tensor, residual_inp_: torch.Tensor, weight_: torch.Tensor
) -> torch.Tensor:
    """all_reduce(input_) + residual, whole on every rank, from a sequence-parallel residual.
    ``weight_`` is only the hidden size's witness (the norm weight of the layer)."""
    return get_tp_group().sp_allreduce_add_residual(input_, residual_inp_, weight_)
