# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""INT4 sequence-parallel reduce-scatter and all-gather, chosen by size.

A sequence-parallel layer reduce-scatters a bf16 ``[T, H]`` activation over a
tensor-parallel group and all-gathers it back, and the caller has an exact
collective for both (an IPC kernel, RCCL). ``SequenceParallelCollectives``
runs the INT4 single-phase kernels of ``FlyQuickAllReduce`` instead where the
payload is inside the window of ``allreduce_policy.SP_INT4_WINDOWS`` for this
platform, and returns ``None`` everywhere else, which means "not served here:
continue with the exact collective". The window counts the bytes of the full
tensor (the reduce-scatter input, the all-gather output), not the padding. A
padded tensor of 4 GiB or more, the limit of the kernels, is not served either,
nor one that padding makes more than ``MAX_PADDING_RATIO`` times larger.
The router owns what the kernels need of the shape: each rank's block is padded
with zero rows to a whole number of tiles, and the result is returned unpadded.

``create_sp_collectives`` is a collective: call it on every rank, outside CUDA
graph capture, with the same ``FlyQuickAllReduce``. It returns ``None`` when
FlyDSL is unavailable, a rank has no window for its platform, the windows
differ, or the INT4 kernels cannot run, and every rank then gets ``None``. After that, whether a
call is served depends only on its shape, its dtype, the window and the
platform, never on a rank's data or addresses, so the ranks of a group always
agree: a rank that took the exact path while a peer ran INT4 would leave the
peer polling for it forever. The call rules of ``FlyQuickAllReduce`` apply to
every served call: one serialized device order for all launches on the
communicator, and the same sequence of calls and sizes on every rank.
"""

from __future__ import annotations

import logging
import math

import torch

from aiter.dist.device_communicators.flydsl_utils import all_ranks_agree_on_plan

logger = logging.getLogger("aiter")

# flydsl is required on Linux and optional on Windows and Triton-only installs;
# its version is checked at import time and an older one raises ImportError.
_flydsl_error: Exception | None = None
try:
    from aiter.ops.flydsl import allreduce_policy as fly_policy
    from aiter.ops.flydsl.allreduce_policy import (
        MAX_PAYLOAD_BYTES,
        PAYLOAD_ALIGN_BYTES,
    )
    from aiter.ops.flydsl.kernels.comm.allreduce_shared import TILE_BYTES
except Exception as exc:  # noqa: BLE001
    # flydsl is absent or too old, or a module of aiter moved: nothing is
    # served, and create_sp_collectives logs the exception, which names it.
    fly_policy = None
    _flydsl_error = exc

ELEMENT_BYTES = torch.bfloat16.itemsize

# The window prices the bytes a call sends, so a served call may move at most
# this many times more once padded. The measured shapes pad by 1.5 % (H=2560)
# and 5.3 % (H=2880); an odd hidden size such as 2561 pads to 10x at the floor.
MAX_PADDING_RATIO = 2


def block_row_unit(world_size: int, hidden: int) -> int:
    """Rows a rank's block must be a multiple of for the full tensor to be a
    whole number of tiles: the block's bytes must be a multiple of
    ``TILE_BYTES / world_size``."""
    block_bytes = TILE_BYTES // world_size
    return block_bytes // math.gcd(block_bytes, ELEMENT_BYTES * hidden)


def _aligned(t: torch.Tensor) -> torch.Tensor:
    """*t* itself when the kernel can read it, else a contiguous aligned copy."""
    if t.is_contiguous() and t.data_ptr() % PAYLOAD_ALIGN_BYTES == 0:
        return t
    return t.clone(memory_format=torch.contiguous_format)


class SequenceParallelCollectives:
    """INT4 reduce-scatter / all-gather over a ``FlyQuickAllReduce``, served
    inside a payload window and ``None`` outside it. Build it with
    ``create_sp_collectives``."""

    def __init__(self, quick, window):
        self._quick = quick
        self._window = window
        self.world_size = quick.world_size

    def _padded_rows(self, rows: int, hidden: int) -> int | None:
        """The rows of a rank's block after padding, or None when the call is not
        served: the bytes of the full tensor are outside the window (padding does
        not count, or a block of a few rows would be served because its padding
        fills whole tiles), the padded tensor is more than ``MAX_PADDING_RATIO``
        times those bytes, or it is 4 GiB or more, the limit of the kernels."""
        unit = block_row_unit(self.world_size, hidden)
        padded = -(-rows // unit) * unit
        sent = self.world_size * rows * hidden * ELEMENT_BYTES
        moved = self.world_size * padded * hidden * ELEMENT_BYTES
        if (
            self._window.contains(sent)
            and moved <= MAX_PADDING_RATIO * sent
            and moved <= MAX_PAYLOAD_BYTES
        ):
            return padded
        return None

    def reduce_scatter(self, inp: torch.Tensor) -> torch.Tensor | None:
        """The block of the element-wise sum over ranks that this rank owns,
        ``[T / world_size, H]``, from this rank's bf16 ``[T, H]`` partial; the
        rows ``[rank * T/W, (rank + 1) * T/W)`` of the sum. ``None`` when not
        served: another dtype, not a 2-D tensor, ``T`` not divisible by the
        group size, a payload outside the window, more than
        ``MAX_PADDING_RATIO`` times the payload once padded, or a padded tensor
        of 4 GiB or more."""
        w = self.world_size
        if inp.dtype != torch.bfloat16 or inp.dim() != 2 or inp.shape[0] % w:
            return None
        rows, hidden = inp.shape[0] // w, inp.shape[1]
        padded = self._padded_rows(rows, hidden)
        if padded is None:
            return None
        if padded == rows:
            src = _aligned(inp)
        else:
            src = inp.new_empty((w, padded, hidden))
            src[:, :rows] = inp.reshape(w, rows, hidden)
            src[:, rows:].zero_()
        out = inp.new_empty((padded, hidden))
        self._quick.reduce_scatter(src.view(w * padded, hidden), out)
        return out[:rows]

    def all_gather(self, inp: torch.Tensor) -> torch.Tensor | None:
        """The ``[world_size * rows, H]`` concatenation, in rank order, of every
        rank's bf16 ``[rows, H]`` block. ``None`` when not served: another
        dtype, not a 2-D tensor, a payload outside the window, more than
        ``MAX_PADDING_RATIO`` times the payload once padded, or a padded tensor
        of 4 GiB or more."""
        w = self.world_size
        if inp.dtype != torch.bfloat16 or inp.dim() != 2:
            return None
        rows, hidden = inp.shape
        padded = self._padded_rows(rows, hidden)
        if padded is None:
            return None
        if padded == rows:
            src = _aligned(inp)
        else:
            src = inp.new_empty((padded, hidden))
            src[:rows] = inp
            src[rows:].zero_()
        full = inp.new_empty((w * padded, hidden))
        self._quick.all_gather(src, full)
        if padded == rows:
            return full
        return full.view(w, padded, hidden)[:, :rows].reshape(w * rows, hidden)


def create_sp_collectives(quick) -> SequenceParallelCollectives | None:
    """The INT4 sequence-parallel collectives of *quick*, or None when FlyDSL is
    unavailable, a rank has no window for its platform, or the kernels cannot
    run here.

    A collective: every rank calls it, outside CUDA graph capture. The ranks
    first compare their windows, then compile and load the single-phase kernels
    and agree that they can run (``FlyQuickAllReduce.compile_sp``), so the first
    served call launches at once, and a failure on any rank gives every rank
    ``None``.
    """
    window = full = shard = None
    # Every rank votes before any rank returns: one that returned alone would
    # leave its peers waiting in compile_sp's own vote, so nothing before the
    # vote may raise. The vote is plain data: a peer's Window would be unpickled
    # here, which imports FlyDSL again on a rank that has none and raises
    # instead of returning None. It is the window's bounds, or a string naming
    # why this rank declines, which this rank logs.
    vote = None
    try:
        if fly_policy is None:
            vote = f"an import failed: {_flydsl_error!r}"
            logger.warning("INT4 sequence-parallel collectives declined: %s", vote)
        else:
            window = fly_policy.sp_int4_window(
                arch=fly_policy.detect_arch(),
                link=quick.link,
                world_size=quick.world_size,
            )
            if window is None:
                vote = "no INT4 window for this platform"
                logger.info("INT4 sequence-parallel collectives declined: %s", vote)
            else:
                elements = TILE_BYTES // ELEMENT_BYTES
                full = torch.empty(elements, dtype=torch.bfloat16, device=quick.device)
                shard = torch.empty(
                    elements // quick.world_size,
                    dtype=torch.bfloat16,
                    device=quick.device,
                )
                vote = {"min": window.min, "max": window.max}
    except Exception as exc:  # noqa: BLE001
        vote = f"setup failed: {exc!r}"
        logger.warning("INT4 sequence-parallel collectives declined: %s", vote)
    if not all_ranks_agree_on_plan(
        vote, quick.group, owner="INT4 sequence-parallel collectives"
    ):
        return None
    # compile_sp raises on every rank together: _sp_preflight catches each local
    # failure (engine and codec rules, tensors, builds, residency) and every rank
    # reaches its all_gather_object vote before any raises. Its one check before
    # that vote refuses CUDA graph capture, which this factory's contract excludes.
    try:
        quick.compile_sp(full, shard)
    except Exception as exc:  # noqa: BLE001
        logger.warning("INT4 sequence-parallel collectives are unavailable: %s", exc)
        return None
    return SequenceParallelCollectives(quick, window)
