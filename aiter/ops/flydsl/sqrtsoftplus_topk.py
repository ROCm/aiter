# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL ``topk_gating(score_func="sqrtsoftplus")`` for gfx950 and gfx1250.

gfx950 serves 384 experts/top-6 and 128 experts/top-3 with one wave per row.
gfx1250 serves 384/top-6 with wave32 blocks: one wave below 256 rows and four
waves at 256..257 rows. Its default route covers 65..257 rows; the temporary
``AITER_V41_FLYDSL_TOPK`` opt-in also permits 1..64 rows for comparison.
Larger gfx1250 calls keep the existing backend until their timing is validated.
Without a placement, outputs match HIP ``topk_gating_kernel_opt`` bit for bit.

With an expert placement (``ExpertPlacement``, or ``aiter.topk_gating_placed``)
the same launch also writes physical slot ids instead of logical expert ids and
can count them; the selection, its order and the weights stay bit for bit
those of the unplaced kernel, and so of HIP."""

import os
from dataclasses import dataclass
from functools import lru_cache

import torch

from ...jit.utils.chip_info import get_gfx_runtime
from .kernels.tensor_shim import _run_compiled, current_stream_arg
from .kernels.topk.sqrtsoftplus_topk import (
    SQRTSOFTPLUS_TOPK_SHAPES,
    build_sqrtsoftplus_topk_module,
)
from .kernels.topk.topk_launch import _launcher_on

_V41_WAVE32 = os.getenv("AITER_V41_FLYDSL_TOPK", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)


def _plain_tensors(tensors) -> bool:
    """Whether each of ``tensors`` is a tensor whose ``data_ptr()`` holds its values:
    strided (not sparse), and with no lazy negation or conjugation pending.
    The kernel reads raw pointers, so e.g. an int32 ``_neg_view()`` -- which is
    contiguous -- would be read as +1 where it means -1. Metadata only."""
    return all(
        isinstance(t, torch.Tensor)
        and t.layout == torch.strided
        and not t.is_neg()
        and not t.is_conj()
        for t in tensors
    )


def sqrtsoftplus_topk_supported(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor | None,
    need_renorm: bool,
    routed_scaling_factor: float,
    score_func: str,
    num_shared_experts: int,
    num_valid_rows: torch.Tensor | None,
) -> bool:
    """Whether this ``topk_gating`` call is the kernel's. Metadata only, nothing is read."""
    if score_func != "sqrtsoftplus" or num_shared_experts != 0:
        return False
    if type(need_renorm) is not bool or type(routed_scaling_factor) not in (int, float):
        return False
    tensors = (topk_weights, topk_indices, gating_output, correction_bias)
    if not _plain_tensors(tensors):
        return False
    if not gating_output.is_cuda or any(
        t.device != gating_output.device for t in tensors
    ):
        return False
    if gating_output.dim() != 2 or topk_indices.dim() != 2 or topk_weights.dim() != 2:
        return False
    rows, experts = gating_output.shape
    topk = topk_indices.shape[1]
    if (experts, topk) not in SQRTSOFTPLUS_TOPK_SHAPES:
        return False
    if (
        rows < 1
        or gating_output.dtype != torch.bfloat16
        or gating_output.stride(1) != 1
        or (rows > 1 and gating_output.stride(0) < experts)
        or correction_bias.shape != (experts,)
        or correction_bias.dtype != torch.float32
        or correction_bias.stride(0) != 1
        or topk_indices.shape[0] != rows
        or topk_weights.shape[0] != rows
        or topk_weights.shape[1] < topk
        or topk_weights.dtype != torch.float32
        or topk_indices.dtype != torch.int32
        or topk_weights.stride(1) != 1
        or topk_indices.stride(1) != 1
        or (rows > 1 and topk_weights.stride(0) != topk_indices.stride(0))
        or (rows > 1 and topk_indices.stride(0) < topk)
        # buffer offsets are 32-bit
        or rows * max(gating_output.stride(0), experts) >= 2**30
    ):
        return False
    if num_valid_rows is not None and (
        not isinstance(num_valid_rows, torch.Tensor)
        or num_valid_rows.dtype != torch.int32
        or num_valid_rows.numel() < 1
        or num_valid_rows.device != gating_output.device
        or not num_valid_rows.is_contiguous()
    ):
        return False
    arch = get_gfx_runtime()
    return arch == "gfx950" or (
        arch == "gfx1250"
        and (experts, topk) == (384, 6)
        and rows <= 257
        and (_V41_WAVE32 or rows >= 65)
    )


@lru_cache(maxsize=1024)
def _router_launcher(device, experts, topk, rows, has_valid, renorm):
    # Cache only metadata and the per-device launcher, never tensors or scratch.
    wave32 = get_gfx_runtime() == "gfx1250"
    launcher = build_sqrtsoftplus_topk_module(
        experts,
        topk,
        has_valid,
        renorm,
        wave32=wave32,
        waves_per_block=(
            4 if wave32 and (experts, topk) == (384, 6) and rows >= 256 else 1
        ),
    )
    return _launcher_on(launcher, device)


@dataclass(frozen=True)
class ExpertPlacement:
    """Where ``sqrtsoftplus_topk`` places the selected experts, for one MoE
    layer as one data-parallel (DP) rank routes: a logical -> physical expert
    map, as an expert-parallel load balancer (EPLB) with redundant experts lays
    one out. Row ``r``'s selected logical expert ``e`` is written as the
    physical slot

    - ``dispatch[e]`` when ``dispatch[e] >= 0`` (this rank holds a replica);
    - else ``replicas[e, h % max(replica_count[e], 1)]``, where ``h`` is the low
      32 bits of ``(r * dp_size + dp_rank) * 2654435769`` (Knuth's
      multiplicative hash of the row's index across the DP group) and the
      remainder is unsigned 32-bit. ``replicas[e, :replica_count[e]]`` are
      ``e``'s slots; the replica a forced-remote row reads thus depends only on
      its token index, so every rank spreads a remote expert's rows over all of
      its replicas the same way.

    A pad row (at or past ``num_valid_rows[0]``) writes -1 and counts nothing.
    With ``load``, each live row also adds one to ``load[slot]`` for each
    selected slot in ``[0, len(load))``, while ``record_on[0]`` is non-zero.
    Every tensor is read on device at launch, so a captured graph follows
    in-place updates of any of them. ``expert_placement_supported`` says
    which placements the kernel takes."""

    dispatch: torch.Tensor  # int32 [experts]
    replica_count: torch.Tensor  # int32 [experts]
    replicas: torch.Tensor  # int32 [experts, num_replicas], contiguous
    load: torch.Tensor | None = None  # int32 [num_physical]
    record_on: torch.Tensor | None = None  # int32 [>= 1], required with load
    dp_size: int = 1
    dp_rank: int = 0


def placement_tables_supported(
    gating_output: torch.Tensor,
    dispatch: torch.Tensor,
    replica_count: torch.Tensor,
    replicas: torch.Tensor,
    load: torch.Tensor | None = None,
    record_on: torch.Tensor | None = None,
    dp_size: int = 1,
    dp_rank: int = 0,
) -> bool:
    """Whether the kernel takes these placement tables (see ``ExpertPlacement``)
    for this gating output (one ``sqrtsoftplus_topk_supported`` accepts): int32,
    contiguous, plain (``_plain_tensors``) and on its device; ``record_on``
    (>= 1 element) with ``load``; ``dp_size`` / ``dp_rank`` Python ints with
    0 <= dp_rank < dp_size < 2**31. Metadata only, nothing is read."""
    if gating_output.is_cuda and get_gfx_runtime() == "gfx1250":
        # Only the plain wave32 router is supported; keep placement on gfx950.
        return False
    tables = (dispatch, replica_count, replicas)
    if load is not None:
        tables += (load, record_on)
    if not _plain_tensors(tables):
        return False
    device = gating_output.device
    if any(
        t.dtype != torch.int32 or t.device != device or not t.is_contiguous()
        for t in tables
    ):
        return False
    experts = gating_output.shape[-1]
    if dispatch.shape != (experts,) or replica_count.shape != (experts,):
        return False
    # The replica table is read through one 32-bit buffer of
    # experts * num_replicas int32 records.
    if replicas.dim() != 2 or replicas.shape[0] != experts:
        return False
    if replicas.shape[1] < 1 or replicas.numel() >= 2**29:
        return False
    if load is not None and (
        load.dim() != 1 or not 1 <= load.numel() < 2**31 or record_on.numel() < 1
    ):
        return False
    if type(dp_size) is not int or type(dp_rank) is not int:
        return False
    return 0 <= dp_rank < dp_size < 2**31


def expert_placement_supported(
    placement: ExpertPlacement, gating_output: torch.Tensor
) -> bool:
    """Whether ``sqrtsoftplus_topk`` takes ``placement`` for this gating output
    (``placement_tables_supported``). Metadata only, nothing is read."""
    return placement_tables_supported(
        gating_output,
        placement.dispatch,
        placement.replica_count,
        placement.replicas,
        placement.load,
        placement.record_on,
        placement.dp_size,
        placement.dp_rank,
    )


def sqrtsoftplus_topk(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    need_renorm: bool = True,
    routed_scaling_factor: float = 1.0,
    num_valid_rows: torch.Tensor | None = None,
    placement: ExpertPlacement | None = None,
) -> None:
    """Writes ``topk_weights`` / ``topk_indices`` in place, for a call
    ``sqrtsoftplus_topk_supported`` accepts. With ``placement`` the ids are
    physical slots (see ``ExpertPlacement``) and the weights and the selection
    are the same; a placement ``expert_placement_supported`` rejects raises
    ValueError before anything is launched."""
    if placement is not None:
        if not expert_placement_supported(placement, gating_output):
            # The kernel reads the tables as int32 [experts] / [experts, n] on
            # the gating output's GPU; anything else would write wrong slot ids.
            raise ValueError(
                "sqrtsoftplus_topk: placement not supported for this call "
                "(see expert_placement_supported)"
            )
        _launch_placed(
            topk_weights,
            topk_indices,
            gating_output,
            correction_bias,
            need_renorm,
            routed_scaling_factor,
            num_valid_rows,
            placement.dispatch,
            placement.replica_count,
            placement.replicas,
            placement.load,
            placement.record_on,
            placement.dp_size,
            placement.dp_rank,
        )
        return
    device = gating_output.device.index
    if torch._C._cuda_getDevice() != device:
        # The launcher lookup, a first build and the launch all run on the
        # tensors' GPU: FlyDSL loads a build into, and launches on, the current
        # device.
        with torch.cuda.device(device):
            sqrtsoftplus_topk(
                topk_weights,
                topk_indices,
                gating_output,
                correction_bias,
                need_renorm,
                routed_scaling_factor,
                num_valid_rows,
            )
        return
    rows, experts = gating_output.shape
    topk = topk_indices.shape[1]
    exe = _router_launcher(
        device, experts, topk, rows, num_valid_rows is not None, bool(need_renorm)
    )
    # Unread without a count; any device tensor stands in for the argument.
    nvr = num_valid_rows if num_valid_rows is not None else correction_bias
    _run_compiled(
        exe,
        gating_output.data_ptr(),
        correction_bias.data_ptr(),
        topk_weights.data_ptr(),
        topk_indices.data_ptr(),
        nvr.data_ptr(),
        gating_output.stride(0) if rows > 1 else experts,
        topk_indices.stride(0) if rows > 1 else topk,
        # A runtime FP32 argument, as the HIP kernel takes it: any value, -0.0,
        # +-Inf and NaN included, shares one build.
        float(routed_scaling_factor),
        rows,
        current_stream_arg(gating_output.device),
    )


def _launch_placed(
    topk_weights,
    topk_indices,
    gating_output,
    correction_bias,
    need_renorm,
    routed_scaling_factor,
    num_valid_rows,
    dispatch,
    replica_count,
    replicas,
    load,
    record_on,
    dp_size,
    dp_rank,
) -> None:
    """The placed launch, for a call ``sqrtsoftplus_topk_supported`` and
    ``placement_tables_supported`` both accept; it checks neither (its callers
    have)."""
    device = gating_output.device.index
    if torch._C._cuda_getDevice() != device:
        # As in sqrtsoftplus_topk: look up, build and launch on the tensors' GPU.
        with torch.cuda.device(device):
            _launch_placed(
                topk_weights,
                topk_indices,
                gating_output,
                correction_bias,
                need_renorm,
                routed_scaling_factor,
                num_valid_rows,
                dispatch,
                replica_count,
                replicas,
                load,
                record_on,
                dp_size,
                dp_rank,
            )
        return
    rows, experts = gating_output.shape
    topk = topk_indices.shape[1]
    record = load is not None
    launcher = build_sqrtsoftplus_topk_module(
        experts, topk, num_valid_rows is not None, bool(need_renorm), True, record
    )
    nvr = num_valid_rows if num_valid_rows is not None else correction_bias
    exe = _launcher_on(launcher, device)
    # Unread without a record; the dispatch table stands in.
    if not record:
        load = record_on = dispatch
    _run_compiled(
        exe,
        gating_output.data_ptr(),
        correction_bias.data_ptr(),
        topk_weights.data_ptr(),
        topk_indices.data_ptr(),
        nvr.data_ptr(),
        gating_output.stride(0) if rows > 1 else experts,
        topk_indices.stride(0) if rows > 1 else topk,
        float(routed_scaling_factor),
        dispatch.data_ptr(),
        replica_count.data_ptr(),
        replicas.data_ptr(),
        load.data_ptr(),
        record_on.data_ptr(),
        replicas.shape[1],
        load.numel() if record else 0,
        dp_size,
        dp_rank,
        rows,
        current_stream_arg(gating_output.device),
    )
