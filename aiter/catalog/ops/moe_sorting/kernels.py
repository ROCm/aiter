# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The kernels of ``moe_sorting``: CK, OPUS, two FlyDSL sorts and the MXFP4 auxiliary sort.

Not kernels of this operation: ``fused_moe_bf16_asm.moe_sorting_ck`` calls the CK
binding with a capacity that is not whole blocks; the FlyDSL HERD sort and the
fused sort + MX quantization kernels also select routes or quantize activations;
Triton's ``moe_routing`` sort builds a different layout.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import torch

from aiter.catalog.ops.moe_sorting.api import (
    MoeSorting_Input,
    MoeSorting_Output,
    MoeSorting_Shape,
    moe_buf_is_used,
    moe_sorting_op,
    sorted_capacity,
)
from aiter.catalog.registry import DeviceInfo, NoTunables, Unsupported
from aiter.moev2.segments.sort import _adaptive_moe_sort, _mxfp4_aux_instance_supported
from aiter.ops.flydsl.kernels.moe_sorting_onewg import (
    MAX_TOKENS,
    NUM_EXPERTS,
    TOKEN_TIERS,
    _fits,
    moe_sorting_onewg,
)
from aiter.ops.flydsl.moe_sorting import flydsl_moe_sorting_fwd
from aiter.ops.moe_mxfp4_aux import MXFP4_MOE_SUPPORTED_SHAPES, mxfp4_moe_sort
from aiter.ops.moe_sorting import moe_sorting_fwd
from aiter.ops.moe_sorting_opus import (
    moe_sorting_opus_fwd,
    moe_sorting_opus_get_workspace_size,
)

POLICY = {"oneshot": 1, "multiphase": 2}


@dataclass(frozen=True)
class SortSchedule:
    """The bindings' ``dispatch_policy`` other than 0, which lets the kernel choose."""

    policy: Literal["oneshot", "multiphase"]


def _plain_sort(shape: MoeSorting_Shape) -> bool:
    """The layout every kernel produces, from int32 ids and fp32 weights."""
    return (
        shape.host_sort
        and shape.ids_dtype == "torch.int32"
        and shape.weights_dtype == "torch.float32"
        and shape.contiguous
    )


Buffers = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def _buffers(x: MoeSorting_Input) -> Buffers:
    device = x.topk_ids.device
    tokens, topk = x.topk_ids.shape
    capacity = sorted_capacity(tokens, topk, x.num_experts, x.block_size)
    if not moe_buf_is_used(x):
        moe_buf = torch.empty((0, 0), dtype=x.moebuf_dtype, device=device)
    elif x.output is not None:
        moe_buf = x.output
    else:
        moe_buf = torch.empty(
            (tokens, x.model_dim), dtype=x.moebuf_dtype, device=device
        )
    return (
        torch.empty(capacity, dtype=torch.int32, device=device),
        torch.empty(capacity, dtype=torch.float32, device=device),
        torch.empty(capacity // x.block_size, dtype=torch.int32, device=device),
        torch.empty(2, dtype=torch.int32, device=device),
        moe_buf,
    )


def _schedules(shape: MoeSorting_Shape, oneshot: bool = True) -> Iterator[SortSchedule]:
    # Both libraries route 512 experts and more away from the one-shot kernel.
    if oneshot and shape.num_experts < 512:
        yield SortSchedule("oneshot")
    yield SortSchedule("multiphase")


def run_ck(x: MoeSorting_Input, instance: SortSchedule) -> MoeSorting_Output:
    out = _buffers(x)
    moe_sorting_fwd(
        x.topk_ids,
        x.topk_weights,
        *out,
        x.num_experts,
        x.block_size,
        x.expert_mask,
        x.num_local_tokens,
        POLICY[instance.policy],
    )
    return out


def ck_instances(shape: MoeSorting_Shape, target: DeviceInfo) -> Iterator[SortSchedule]:
    if (
        target.arch in ("gfx942", "gfx950")
        and _plain_sort(shape)
        and not shape.local_topk_ids
        and not shape.output_aux
    ):
        # The one-shot kernel writes dropped (-1) routes into the padding of
        # the last block.
        yield from _schedules(shape, oneshot=not shape.dropped_routes)


moe_sorting_op.register_kernel(
    moe_sorting_fwd,
    run_ck,
    backend="ck",
    instance_type=SortSchedule,
    available_instances=ck_instances,
)


def run_opus(x: MoeSorting_Input, instance: SortSchedule) -> MoeSorting_Output:
    out = _buffers(x)
    tokens, topk = x.topk_ids.shape
    policy = POLICY[instance.policy]
    workspace_size = moe_sorting_opus_get_workspace_size(
        tokens, x.num_experts, topk, policy, x.topk_ids.get_device()
    )
    workspace = (
        torch.empty(workspace_size, dtype=torch.uint8, device=x.topk_ids.device)
        if workspace_size > 0
        else None
    )
    local_ids = torch.empty_like(x.topk_ids) if x.return_local_topk_ids else None
    aux: MoeSorting_Output = ()
    if x.output_aux:
        aux = (torch.empty_like(out[0]), torch.empty_like(x.topk_ids).view(-1))
    moe_sorting_opus_fwd(
        x.topk_ids,
        x.topk_weights,
        *out,
        x.num_experts,
        x.block_size,
        x.expert_mask,
        x.num_local_tokens,
        workspace,
        policy,
        local_ids,
        *(aux or (None, None)),
    )
    return (*out, *aux, *((local_ids,) if local_ids is not None else ()))


def opus_instances(
    shape: MoeSorting_Shape, target: DeviceInfo
) -> Iterator[SortSchedule]:
    if target.arch in ("gfx942", "gfx950", "gfx1250") and _plain_sort(shape):
        yield from _schedules(shape)


moe_sorting_op.register_kernel(
    moe_sorting_opus_fwd,
    run_opus,
    backend="opus",
    instance_type=SortSchedule,
    available_instances=opus_instances,
)


def run_flydsl(x: MoeSorting_Input, _: NoTunables) -> MoeSorting_Output:
    out = _buffers(x)
    flydsl_moe_sorting_fwd(
        x.topk_ids,
        x.topk_weights,
        *out,
        x.num_experts,
        x.block_size,
        x.expert_mask,
        x.num_local_tokens,
    )
    return out


def flydsl_instances(
    shape: MoeSorting_Shape, target: DeviceInfo
) -> Iterator[NoTunables]:
    # One-shot or multi-phase follows from the shape; the wrapper has no override.
    if (
        target.arch in ("gfx942", "gfx950", "gfx1250")
        and _plain_sort(shape)
        and not shape.local_topk_ids
        and not shape.output_aux
    ):
        yield NoTunables()


moe_sorting_op.register_kernel(
    flydsl_moe_sorting_fwd,
    run_flydsl,
    backend="flydsl",
    instance_type=NoTunables,
    available_instances=flydsl_instances,
)


@dataclass(frozen=True)
class OnewgPlacement:
    """``rank``: a pair's row is its arrival rank within the expert, else an atomic cursor."""

    rank: bool


def run_onewg(x: MoeSorting_Input, instance: OnewgPlacement) -> MoeSorting_Output:
    out = _buffers(x)
    moe_sorting_onewg(
        x.topk_ids,
        x.topk_weights,
        *out[:4],
        x.num_experts,
        x.block_size,
        rank=instance.rank,
    )
    return out


def onewg_instances(
    shape: MoeSorting_Shape, target: DeviceInfo
) -> Iterator[OnewgPlacement]:
    # It clears no moe_buf and places pairs in no fixed order inside an expert,
    # so it serves only unordered calls without accumulation. Its wave-64 scan
    # is verified on gfx950 only.
    if not (
        target.arch == "gfx950"
        and _plain_sort(shape)
        and shape.unordered
        and not shape.accumulate
        and not shape.expert_mask
        and not shape.local_tokens
        and not shape.local_topk_ids
        and not shape.output_aux
        and shape.num_experts == NUM_EXPERTS
        and 1 <= shape.tokens <= MAX_TOKENS
        and shape.block_size in (16, 32, 64)
        and 1 <= shape.topk <= 8
    ):
        return
    tier = next(t for t in TOKEN_TIERS if shape.tokens <= t)
    if _fits(tier, shape.topk, shape.block_size):
        yield OnewgPlacement(rank=True)
        yield OnewgPlacement(rank=False)


moe_sorting_op.register_kernel(
    moe_sorting_onewg,
    run_onewg,
    backend="flydsl",
    instance_type=OnewgPlacement,
    available_instances=onewg_instances,
)


def run_mxfp4_aux(x: MoeSorting_Input, _: NoTunables) -> MoeSorting_Output:
    topk = x.topk_ids.shape[1]
    if not _mxfp4_aux_instance_supported(
        x.num_experts, topk, x.model_dim, x.block_size, x.accumulate
    ):
        raise Unsupported("no generated auxiliary sort instance for this shape")
    return _adaptive_moe_sort(
        x.topk_ids,
        x.topk_weights,
        x.num_experts,
        topk,
        x.block_size,
        x.model_dim,
        atomic=x.accumulate,
        emit_aux=True,
        moebuf_dtype=x.moebuf_dtype,
        num_local_tokens=x.num_local_tokens,
        output=x.output,
    )


_MXFP4_AUX_SORT_KEYS = frozenset(
    (experts, hidden, topk) for experts, hidden, _, topk in MXFP4_MOE_SUPPORTED_SHAPES
)


def mxfp4_aux_instances(
    shape: MoeSorting_Shape, target: DeviceInfo
) -> Iterator[NoTunables]:
    # Generated per (experts, hidden, topk) for the MXFP4 MoE shapes, and its
    # support probe finds only block_size 16 instances.
    if (
        target.arch == "gfx950"
        and _plain_sort(shape)
        and shape.output_aux
        and shape.moebuf_dtype == "torch.bfloat16"
        and not shape.expert_mask
        and not shape.local_topk_ids
        and shape.block_size == 16
        and (shape.num_experts, shape.model_dim, shape.topk) in _MXFP4_AUX_SORT_KEYS
    ):
        yield NoTunables()


moe_sorting_op.register_kernel(
    mxfp4_moe_sort,
    run_mxfp4_aux,
    backend="hip",
    instance_type=NoTunables,
    available_instances=mxfp4_aux_instances,
)
