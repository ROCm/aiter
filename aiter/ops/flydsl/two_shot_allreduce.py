# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host launch for the gfx1250 two-shot all-reduce of large bf16 messages."""

from __future__ import annotations

from typing import NamedTuple

import torch
from flydsl.expr.typing import Int32, Int64

from .allreduce_policy import select_rung
from .comm_collectives_host_shared import (
    DEFAULT_WAIT_TRIPS,
    BoundedWaits,
    _cuda_index,
    check_launch_outside_capture,
    check_payload,
    preload_launcher,
)
from .kernels.comm.two_shot_allreduce import (
    MAX_WORLD,
    ROW_BYTES,
    host_error_at_i32,
    make_two_shot_allreduce_kernel,
    two_shot_inbox_slots,
    two_shot_state_i32,
)
from .kernels.tensor_shim import _run_compiled, current_stream_arg

# One block per compute unit.
_BLOCKS = 256
# Remote stores are slower into slots that start off a 64 KiB boundary.
_SLOT_ALIGN = 64 * 1024
# With slots a multiple of 8 such steps apart, or one step beside it, a TP4 call is up
# to 10% slower. At a distance of 3 modulo 8, up to eight slots in a row all differ.
_SLOT_CYCLE, _SLOT_PHASE = 8, 3


class TwoShotSetting(NamedTuple):
    """Kernel setting for messages of at least ``min_bytes``."""

    min_bytes: int
    waves: int  # waves per role in a block
    rows: int  # 512 B rows of a chunk, per peer
    slots: int  # chunks in the LDS ring


# The messages the kernel serves by default per world size, first and last size
# in bytes. gfx1250, bf16 in a CUDA graph, us an all-reduce, against the Lamport
# two-shot (up to 32 MiB) and RCCL:
#            3.4 MB   4.2 MB   8.4 MB   14.7 MB  33.5 MB  52.7 MB  111.4 MB
#   TP4      11.1     11.3     14.7     20.4     39.7     58.4     114.6
#   Lamport  11.2     14.8     19.4     27.7     54.1     -        -
#   RCCL     20.5     33.6     36.9     40.7     78.5     86.8     164.3
#   TP2      9.5      9.9      12.0     15.7     27.4     39.5     76.8
#   Lamport  10.6     10.9     15.8     25.0     49.5     -        -
#   RCCL     11.2     20.6     22.9     25.0     57.0     75.7     140.9
# TP8 is not measured and has no default.
TWO_SHOT_RANGE = {2: (3 << 20, 128 << 20), 4: (3 << 20, 128 << 20)}

# The settings per world size, in ascending order of size.
TWO_SHOT_LADDER = {
    2: (TwoShotSetting(0, 2, 8, 4), TwoShotSetting(14 << 20, 2, 16, 2)),
    4: (
        TwoShotSetting(0, 2, 4, 4),
        # up to 16 MiB in two chunks a wave, so without the counters
        TwoShotSetting(14 << 20, 2, 8, 4),
        TwoShotSetting(17 << 20, 2, 4, 4),
        TwoShotSetting(48 << 20, 1, 8, 4),
    ),
    8: (TwoShotSetting(0, 1, 4, 4),),
}


def two_shot_slot_bytes(world_size: int, max_bytes: int) -> int:
    """Distance between the inbox slots, one segment each. Fixed for an inbox: the
    slots must not move from call to call."""
    row = world_size * ROW_BYTES
    segment = (max_bytes + row - 1) // row * ROW_BYTES
    steps = (segment + _SLOT_ALIGN - 1) // _SLOT_ALIGN
    return (steps + (_SLOT_PHASE - steps) % _SLOT_CYCLE) * _SLOT_ALIGN


def two_shot_inbox_bytes(world_size: int, max_bytes: int) -> int:
    """Size of a rank's inbox for messages of up to *max_bytes*."""
    slots = two_shot_inbox_slots(world_size)
    return slots * two_shot_slot_bytes(world_size, max_bytes)


class TwoShotAllReduce(BoundedWaits):
    """Launch wrapper for ``two_shot_allreduce``.

    ``inbox_ptrs``: the inbox of every rank, by rank, mapped into this process,
    ``two_shot_inbox_bytes`` each. Every byte must be ``SENTINEL_FILL_BYTE`` on
    every rank before any rank makes its first call. All ranks make the same calls
    in the same order, each rank on one stream.
    """

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        inbox_ptrs: list[int],
        max_bytes: int,
        device: torch.device,
        ladder: tuple[TwoShotSetting, ...] | None = None,
        wait_trips: int = DEFAULT_WAIT_TRIPS,
    ):
        if len(inbox_ptrs) != world_size:
            raise ValueError(f"{len(inbox_ptrs)} inboxes for {world_size} ranks")
        # The kernel computes offsets in int32.
        if not 0 < max_bytes <= 1 << 30:
            raise ValueError(f"max_bytes must be up to 1 GiB, got {max_bytes}")
        if not 0 < wait_trips < 1 << 31:
            raise ValueError(f"wait_trips must fit int32, got {wait_trips}")
        owner = "TwoShotAllReduce"
        index = _cuda_index(device, owner=owner)
        super().__init__(owner=owner, rank=rank, device_index=index)
        self.max_bytes = max_bytes
        self._ladder = TWO_SHOT_LADDER[world_size] if ladder is None else ladder
        self._stride = two_shot_slot_bytes(world_size, max_bytes)
        self._wait_trips = wait_trips
        self._inboxes = list(inbox_ptrs) + [0] * (MAX_WORLD - world_size)
        self._state = self._new_state(
            two_shot_state_i32(_BLOCKS), host_error_at_i32(_BLOCKS)
        )
        # The arguments that every launch has in common.
        self._state_args = Int64(self._state.data_ptr()), Int64(self._stride)
        self._inbox_args = tuple(Int64(p) for p in self._inboxes)
        self._launch = {}
        for setting in self._ladder:
            _, waves, rows, slots = setting
            if setting[1:] not in self._launch:
                self._launch[setting[1:]] = make_two_shot_allreduce_kernel(
                    world_size=world_size,
                    rank=rank,
                    blocks=_BLOCKS,
                    waves=waves,
                    rows=rows,
                    slots=slots,
                )

    def _args(self, inp_ptr: int, out_ptr: int, nbytes: int) -> tuple:
        return (
            Int64(inp_ptr),
            Int64(out_ptr),
            *self._state_args,
            Int32(nbytes),
            Int32(self._wait_trips),
            *self._inbox_args,
            current_stream_arg(self._device_index),
        )

    def preload(self) -> None:
        """Compile and load every kernel, so that a graph capture can launch it."""
        with torch.cuda.device(self._device_index):
            for launch in self._launch.values():
                preload_launcher(launch, *self._args(0, 0, 0))

    def allreduce(self, inp: torch.Tensor, out: torch.Tensor) -> None:
        """Sum of *inp* over the ranks into *out*: bf16, contiguous, 16 B aligned,
        whole 16 B packs, up to ``max_bytes``. Raises if an earlier call failed."""
        self.check()
        nbytes = check_payload(
            inp, out, device_index=self._device_index, owner="TwoShotAllReduce"
        )
        if nbytes > self.max_bytes:
            raise ValueError(f"{nbytes} bytes for an inbox of {self.max_bytes}")
        if nbytes == 0:
            return  # a launch would advance the call number without the peers
        launch = self._launch[select_rung(self._ladder, nbytes)[1:]]
        check_launch_outside_capture(launch, owner="TwoShotAllReduce")
        _run_compiled(launch, *self._args(inp.data_ptr(), out.data_ptr(), nbytes))
