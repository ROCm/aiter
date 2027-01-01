# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host launch for the gfx1250 all-reduce of a few bf16 rows with the attention
residual in the same kernel."""

from __future__ import annotations

from typing import NamedTuple

import torch
from flydsl.expr.typing import Float32, Int32, Int64

from .comm_collectives_host_shared import (
    DEFAULT_WAIT_TRIPS,
    BoundedWaits,
    _cuda_index,
    check_launch_outside_capture,
    preload_launcher,
)
from .kernels.comm.allreduce_attn_res import make_allreduce_attn_res_kernel
from .kernels.comm.row_exchange import (
    SLOT_BYTES,
    RowLayout,
    row_host_error_at,
    row_state_i32,
)
from .kernels.comm.two_shot_allreduce import MAX_WORLD
from .kernels.tensor_shim import _run_compiled, current_stream_arg

# What a second hop has to save on the links to be worth its time.
_HOP_BYTES = 4 << 20
# Two blocks of one hop can share a compute unit up to this row length.
_SHARED_UNIT_ROW_BYTES = 4096
# Values of a row: whole waves of two packs a lane.
HIDDEN_GRAIN = 512


class RowSetting(NamedTuple):
    two_hops: bool
    rows_per_block: int  # rows a reading block takes


def row_setting(n_rows: int, row_bytes: int, world_size: int, units: int):
    """The setting for *n_rows* on a GPU of *units* compute units.

    One hop, where a second one would not save enough traffic, and as long as every
    block has a compute unit for itself, or short rows. With two hops a reading block
    takes two rows where there would be more blocks than units.
    """
    n = world_size
    saved = n_rows * row_bytes * (n - 1) * (n - 2) // n
    alone = 2 * n_rows <= units or row_bytes <= _SHARED_UNIT_ROW_BYTES
    if saved == 0 or (saved <= _HOP_BYTES and alone):
        return RowSetting(False, 1)
    blocks = n_rows + 2 * -(-n_rows // n)
    return RowSetting(True, 1 if blocks <= units else 2)


class AllReduceAttnRes(BoundedWaits):
    """Launch wrapper for ``allreduce_attn_res``: rows of ``hidden`` values, up to
    ``max_rows`` of them. One row length an engine: a call puts the sentinel back where
    the call before was read, as far as its own rows reach.

    ``inbox_ptrs``: the inbox of every rank, by rank, mapped into this process,
    ``row_inbox_bytes`` each. Every byte must be ``SENTINEL_FILL_BYTE`` on every rank
    before any rank makes its first call. All ranks make the same calls in the same
    order, each rank on one stream.
    """

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        inbox_ptrs: list[int],
        hidden: int,
        max_rows: int,
        device: torch.device,
        wait_trips: int = DEFAULT_WAIT_TRIPS,
    ):
        if len(inbox_ptrs) != world_size:
            raise ValueError(f"{len(inbox_ptrs)} inboxes for {world_size} ranks")
        if hidden % HIDDEN_GRAIN or not 0 < hidden * 2 <= SLOT_BYTES:
            raise ValueError(f"no kernel for rows of {hidden} values")
        if not 0 < wait_trips < 1 << 31:
            raise ValueError(f"wait_trips must fit int32, got {wait_trips}")
        owner = type(self).__name__
        index = _cuda_index(device, owner=owner)
        super().__init__(owner=owner, rank=rank, device_index=index)
        self.world_size = world_size
        self.hidden = hidden
        self.max_rows = max_rows
        self._units = torch.cuda.get_device_properties(index).multi_processor_count
        self._wait_trips = wait_trips
        self._inboxes = list(inbox_ptrs) + [0] * (MAX_WORLD - world_size)
        self._state = self._new_state(
            row_state_i32(max_rows), row_host_error_at(max_rows)
        )
        self._launches = {}

    def _setting(self, n_rows: int) -> RowSetting:
        return row_setting(n_rows, self.hidden * 2, self.world_size, self._units)

    def _launch(self, setting: RowSetting, quant_fp8: bool):
        """(kernel, its layout)."""
        key = (setting, quant_fp8)
        if key not in self._launches:
            layout = RowLayout(
                world_size=self.world_size,
                rank=self.rank,
                hidden=self.hidden,
                max_rows=self.max_rows,
                two_hops=setting.two_hops,
                rows_per_block=setting.rows_per_block,
            )
            launch = make_allreduce_attn_res_kernel(layout, quant_fp8=quant_fp8)
            self._launches[key] = launch, layout
        return self._launches[key]

    def preload(self) -> None:
        """Compile and load every kernel, so that a graph capture can launch it."""
        settings = {self._setting(n + 1) for n in range(self.max_rows)}
        with torch.cuda.device(self._device_index):
            for setting in sorted(settings):
                for quant_fp8 in (False, True):
                    launch, _ = self._launch(setting, quant_fp8)
                    preload_launcher(launch, *self._args([0] * 9, 0, 0, 0.0, 0.0, 0))

    def _args(self, ptrs, block_stride, meta, eps, out_eps, blocks, quant_max=1.0):
        inp, block_rows, prefix, norm, qk, out_norm, ar_out, out, scale = ptrs
        inboxes = [Int64(p) for p in self._inboxes]
        return (
            Int64(inp),
            Int64(self._state.data_ptr()),
            *[Int64(p) for p in (block_rows, prefix, norm, qk, out_norm)],
            *inboxes[:4],
            Int32(block_stride),
            Int32(meta),
            Int32(self._wait_trips),
            Float32(eps),
            *inboxes[4:],
            Int64(ar_out),
            Int64(out),
            Int64(scale),
            Float32(out_eps),
            Float32(quant_max),
            Int32(blocks),
            current_stream_arg(self._device_index),
        )

    def __call__(
        self,
        inp: torch.Tensor,
        prefix: torch.Tensor | None,
        blocks: torch.Tensor,
        norm_weight: torch.Tensor,
        qk_weight: torch.Tensor,
        out_norm_weight: torch.Tensor | None,
        num_blocks: int,
        block_write_idx: int,
        eps: float,
        out_eps: float,
        out: torch.Tensor,
        *,
        scale: torch.Tensor | None = None,
        ar_out: torch.Tensor | None = None,
        quant_max: float = 1.0,
    ) -> None:
        """All-reduce of *inp*, then ``attn_res_gluon.attn_res(prefix, delta=that)``.

        *prefix* is updated in place, without one the all-reduce is the prefix. *out*:
        bf16, or FP8 with *scale*, a float per row, for ``quant_max``. *ar_out* takes
        the all-reduce. Rows contiguous and 16 B aligned, *inp* not among the outputs.
        Raises if an earlier call failed.
        """
        self.check()
        n_rows, hidden = inp.shape
        if hidden != self.hidden or n_rows > self.max_rows:
            raise ValueError(
                f"{n_rows} rows of {hidden} values for an inbox of {self.max_rows} "
                f"rows of {self.hidden}"
            )
        write_idx = max(block_write_idx, -1) + 1
        if not 0 <= num_blocks <= 8 or write_idx > 0xFF:
            raise ValueError(f"no kernel for {num_blocks=}, {block_write_idx=}")
        if n_rows == 0:
            return  # a launch would advance the call numbers without the peers
        launch, layout = self._launch(self._setting(n_rows), scale is not None)
        check_launch_outside_capture(launch, owner=self._owner)
        tensors = (inp, blocks, prefix, norm_weight, qk_weight, out_norm_weight)
        ptrs = [
            0 if t is None else t.data_ptr() for t in (*tensors, ar_out, out, scale)
        ]
        args = self._args(
            ptrs,
            blocks.stride(0) * blocks.element_size(),
            num_blocks | write_idx << 8 | n_rows << 16,
            eps,
            out_eps,
            layout.blocks(n_rows),
            quant_max,
        )
        _run_compiled(launch, *args)
