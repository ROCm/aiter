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

from aiter.ops.enum import QuantType
from aiter.utility.dtypes import fp4x2, fp8

from .parallel_state import (
    get_custom_group,
    get_dp_group,
    get_ep_group,
    get_pp_group,
    get_tp_group,
    has_custom_group,
)

# Fused AR + RMSNorm + quant: which epilogue a (quant_type, quant_dtype) pair asks
# for. quant_type names the quant block (the granularity) or a format, which is a
# granularity and an element type in one name; quant_dtype picks the element type.
# Each supported pair takes one route, named by a trace-safe key.

# Granularity names (and QuantType.per_Token / per_1x128 / per_128x128 / per_1x32).
_FUSED_AR_RMS_GRANULARITY_ALIASES = {
    "per_token": "per_token",
    "per-token": "per_token",
    "per_group": "per_1x128",
    "per-group": "per_1x128",
    "per_1x128": "per_1x128",
    "per_1x32": "per_1x32",
}
# Format names: a granularity and an element type.
_FUSED_AR_RMS_FORMAT_ALIASES = {
    "fp8": ("per_token", fp8),
    "fp8_per_token": ("per_token", fp8),
    "per_token_fp8": ("per_token", fp8),
    "fp8_per_group": ("per_1x128", fp8),
    "per_group_fp8": ("per_1x128", fp8),
    "fp4": ("per_1x32", fp4x2),
    "fp4_e2m1": ("per_1x32", fp4x2),
    "mx_fp4": ("per_1x32", fp4x2),
    "mxfp4": ("per_1x32", fp4x2),
    "mxfp8": ("per_1x32", fp8),
}
# The supported (granularity, element type) pairs and the route each takes. A
# group quant (fused_allreduce_rmsnorm_group_quant) also has an entry in
# ar_rms_group_quant.AR_RMS_GROUP_QUANTS.
_FUSED_AR_RMS_QUANTS = {
    ("per_token", fp8): "per_token",
    ("per_1x128", fp8): "per_group",
    ("per_1x32", fp4x2): "mxfp4",
    ("per_1x32", fp8): "mxfp8",
}
# quant_dtype left out: the element type each granularity meant before it.
_FUSED_AR_RMS_DEFAULT_DTYPE = {"per_token": fp8, "per_1x128": fp8, "per_1x32": fp4x2}
# Every quant_type string by the route it takes with quant_dtype left out.
_FUSED_AR_RMS_QUANT_ALIASES = {
    **{
        name: _FUSED_AR_RMS_QUANTS[(g, _FUSED_AR_RMS_DEFAULT_DTYPE[g])]
        for name, g in _FUSED_AR_RMS_GRANULARITY_ALIASES.items()
    },
    **{
        name: _FUSED_AR_RMS_QUANTS[fmt]
        for name, fmt in _FUSED_AR_RMS_FORMAT_ALIASES.items()
    },
}

# Lookup sets for trace-safe dispatch: `enum == enum` graph-breaks Dynamo, so
# match on int `.value` / string membership instead.
_PER_GROUP_QUANT_ALIASES = frozenset(
    k for k, v in _FUSED_AR_RMS_QUANT_ALIASES.items() if v == "per_group"
)
_PER_GROUP_QUANT_VALUES = frozenset(
    q.value
    for q in (
        getattr(QuantType, "per_1x128", None),
        getattr(QuantType, "per_128x128", None),
    )
    if q is not None
)
_PER_TOKEN_QUANT_VALUES = frozenset(
    q.value for q in (getattr(QuantType, "per_Token", None),) if q is not None
)
_PER_1X32_QUANT_VALUES = frozenset(
    q.value for q in (getattr(QuantType, "per_1x32", None),) if q is not None
)


def _is_per_group_quant(quant_type):
    if isinstance(quant_type, str):
        return quant_type.lower() in _PER_GROUP_QUANT_ALIASES
    return getattr(quant_type, "value", quant_type) in _PER_GROUP_QUANT_VALUES


def _fused_ar_rms_granularity(quant_type):
    """(granularity, the element type its name fixes or None); granularity None
    for a quant_type the fused op does not take."""
    if isinstance(quant_type, str):
        name = quant_type.lower()
        fmt = _FUSED_AR_RMS_FORMAT_ALIASES.get(name)
        if fmt is not None:
            return fmt
        return _FUSED_AR_RMS_GRANULARITY_ALIASES.get(name), None
    v = getattr(quant_type, "value", quant_type)
    if v in _PER_GROUP_QUANT_VALUES:
        return "per_1x128", None
    if v in _PER_TOKEN_QUANT_VALUES:
        return "per_token", None
    if v in _PER_1X32_QUANT_VALUES:
        return "per_1x32", None
    return None, None


def _canonical_fused_ar_rms_quant_type(quant_type, quant_dtype=None):
    """Trace-safe route key ("per_token" / "per_group" / "mxfp4" / "mxfp8") of a
    (quant_type, quant_dtype) pair.

    quant_type is a granularity (a QuantType or its name) or a format name;
    quant_dtype picks the element type, and None keeps the one the format names
    or the granularity meant before quant_dtype (FP4 for per_1x32, else FP8).
    Reduces the pybind enum via int ``.value`` (never ``enum == enum``, which
    graph-breaks Dynamo) so downstream string guards match under torch.compile.
    """
    granularity, named_dtype = _fused_ar_rms_granularity(quant_type)
    if granularity is None:
        raise ValueError(
            "unsupported fused AR+RMSNorm quant_type="
            f"{quant_type!r}; expected per_token, per_group/per_1x128, per_1x32, "
            "mxfp4 or mxfp8"
        )
    if quant_dtype is None:
        quant_dtype = (
            _FUSED_AR_RMS_DEFAULT_DTYPE[granularity]
            if named_dtype is None
            else named_dtype
        )
    elif named_dtype is not None and quant_dtype != named_dtype:
        raise ValueError(
            f"quant_type={quant_type!r} names {named_dtype}, "
            f"not quant_dtype={quant_dtype}"
        )
    route = _FUSED_AR_RMS_QUANTS.get((granularity, quant_dtype))
    if route is None:
        supported = ", ".join(f"{g} {d}" for g, d in _FUSED_AR_RMS_QUANTS)
        raise ValueError(
            f"unsupported fused AR+RMSNorm quant {granularity} {quant_dtype}; "
            f"supported: {supported}"
        )
    return route


def _normalize_fused_ar_rms_quant_type(quant_type):
    return _canonical_fused_ar_rms_quant_type(quant_type)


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
    quant_type = _canonical_fused_ar_rms_quant_type(quant_type, quant_dtype)
    if hadamard_rotate and quant_type != "mxfp4":
        raise ValueError("hadamard_rotate is MXFP4-only")

    # Per-group has its own traceable torch.library method; the generic path would
    # hit raw pybind and graph-break.
    if _is_per_group_quant(quant_type):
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
