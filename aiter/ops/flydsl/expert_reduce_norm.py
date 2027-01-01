# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host launch for the gfx1250 sum of the expert outputs, its all-reduce and the
RMSNorm in one kernel."""

from __future__ import annotations

import struct

import torch
from flydsl.expr.typing import Int32, Int64

from .allreduce_attn_res import AllReduceAttnRes
from .comm_collectives_host_shared import (
    check_launch_outside_capture,
    preload_launcher,
)
from .kernels.comm.expert_reduce_norm import make_expert_reduce_norm_kernel
from .kernels.comm.row_exchange import RowLayout
from .kernels.tensor_shim import _run_compiled, current_stream_arg


class ExpertReduceNorm(AllReduceAttnRes):
    """Launch wrapper for ``expert_reduce_norm``, for rows of ``hidden`` values and
    ``topk`` experts a token. ``inbox_ptrs`` and the calls as for the base class, but
    with ``expert_inbox_bytes`` a rank.
    """

    def __init__(self, *, topk: int = 16, **kwargs):
        super().__init__(**kwargs)
        self.topk = topk

    def _rows_per_block(self, n_rows: int) -> int:
        """Rows a reading block takes: 2 where there would be more blocks than compute
        units, if its registers hold the sums of all ranks for them."""
        alone = 2 * n_rows <= self._units or self.world_size > 4
        return 1 if alone else 2

    def _launch(self, rows_per_block: int):
        """(kernel, its layout)."""
        if rows_per_block not in self._launches:
            layout = RowLayout(
                world_size=self.world_size,
                rank=self.rank,
                hidden=self.hidden,
                max_rows=self.max_rows,
                two_hops=False,
                rows_per_block=rows_per_block,
            )
            launch = make_expert_reduce_norm_kernel(layout, topk=self.topk)
            self._launches[rows_per_block] = launch, layout
        return self._launches[rows_per_block]

    def preload(self) -> None:
        """Compile and load every kernel, so that a graph capture can launch it."""
        with torch.cuda.device(self._device_index):
            for rows in {self._rows_per_block(n) for n in (1, self.max_rows)}:
                launch, _ = self._launch(rows)
                preload_launcher(launch, *self._args([0] * 4, 0, 0.0, 0))

    def _args(self, ptrs, n_rows, eps, blocks):
        experts, index, norm, out = ptrs
        inboxes = [Int64(p) for p in self._inboxes]
        return (
            Int64(experts),
            Int64(index),
            Int64(self._state.data_ptr()),
            Int64(norm),
            *inboxes[:4],
            Int32(n_rows),
            Int32(self._wait_trips),
            Int64(struct.unpack("<q", struct.pack("<d", float(eps)))[0]),
            *inboxes[4:],
            Int64(out),
            Int32(blocks),
            current_stream_arg(self._device_index),
        )

    def pays(self, n_rows: int) -> bool:
        """Whether to take this launch and not ``AllReduceAttnRes`` behind the sum of the
        experts. That one adds the squares in another order with two rows a block. And
        with more blocks than compute units the readers here wait for the senders."""
        _, layout = self._launch(self._rows_per_block(n_rows))
        alone = layout.blocks(n_rows) <= self._units
        return alone and self._setting(n_rows).rows_per_block == 1

    def takes(self, experts: torch.Tensor, index: torch.Tensor) -> bool:
        """Whether a call can have these inputs. By shapes only, so all ranks agree."""
        return (
            experts.dtype == torch.bfloat16
            and experts.dim() == 2
            and experts.shape[1] == self.hidden
            and experts.is_contiguous()
            and index.dtype == torch.int32
            and index.is_contiguous()
            and index.numel() <= experts.shape[0]
            and index.numel() % self.topk == 0
            and 0 < index.numel() <= self.max_rows * self.topk
        )

    def __call__(
        self,
        experts: torch.Tensor,
        index: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        out: torch.Tensor,
    ) -> None:
        """*out*, bf16 [tokens, hidden]: the norm of the sums over all ranks of the rows
        ``index[token]`` of *experts*, bf16 [tokens * topk, hidden]. Raises if an earlier
        call failed."""
        self.check()
        if not self.takes(experts, index):
            raise ValueError(
                f"no kernel for {tuple(experts.shape)} {experts.dtype} with "
                f"{tuple(index.shape)} {index.dtype}, {self.topk} experts a token"
            )
        n_rows = index.numel() // self.topk
        launch, layout = self._launch(self._rows_per_block(n_rows))
        check_launch_outside_capture(launch, owner=self._owner)
        ptrs = [t.data_ptr() for t in (experts, index, norm_weight, out)]
        _run_compiled(launch, *self._args(ptrs, n_rows, eps, layout.blocks(n_rows)))
