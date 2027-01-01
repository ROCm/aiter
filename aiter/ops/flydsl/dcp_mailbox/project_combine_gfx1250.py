# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host launch of the gfx1250 DCP LSE combine of projected outputs."""

from __future__ import annotations

import torch

from ..comm_collectives_host_shared import (
    DEFAULT_WAIT_TRIPS,
    launch_preloaded,
    preload_launcher,
)
from ..kernels.dcp_mailbox.combine_gfx1250 import LINE
from ..kernels.dcp_mailbox.project_combine_gfx1250 import (
    DIM,
    LATENT,
    ROWS,
    ProjectLayout,
    make_project_combine_kernel,
)
from ..kernels.tensor_shim import current_stream_arg
from .combine_gfx1250 import DcpLseCombine, check_contiguous

# Blocks of a launch that send and that read. More of them only wait for the links.
SENDERS = 256
READERS = 192
# Up to so many tiles, one more sender a head is up to 10% faster, above it is slower.
SHORT = 60


class DcpProjectCombine(DcpLseCombine):
    """``DcpLseCombine`` of outputs that are still to be multiplied with the matrix of
    their head, [LATENT, DIM] each, in one launch."""

    def __init__(
        self,
        group,
        device: torch.device,
        heads: int,
        max_rows: int,
        *,
        wait_trips: int = DEFAULT_WAIT_TRIPS,
    ):
        super().__init__(group, device, heads, DIM, max_rows, wait_trips=wait_trips)

    def _layout(self, n: int = 1) -> ProjectLayout:
        return ProjectLayout(
            world_size=self.world_size,
            rank=self.rank,
            heads=self.heads,
            max_rows=self.max_rows,
        )

    def _launch(self, n: int = 1):
        if n not in self._launches:
            self._launches[n] = make_project_combine_kernel(self._layout())
        return self._launches[n]

    def preload(self) -> None:
        with torch.cuda.device(self._device_index):
            preload_launcher(self._launch(), *self._args([0] * 6, 1, 0, [0] * 4))

    def _blocks(self, n_tiles: int) -> tuple[int, int]:
        """Blocks of a head: (senders, readers)."""
        senders = max(1, SENDERS // ((self.world_size - 1) * self.heads))
        readers = max(1, READERS // self.heads)
        return min(n_tiles, senders + (n_tiles <= SHORT)), min(n_tiles, readers)

    def _args(self, ptrs, n_rows, n_requests, strides):
        out, w_uv, lse, seq_lens, query_start_loc, res = ptrs
        senders, readers = self._blocks(-(-n_rows // ROWS))
        n_senders = senders * (self.world_size - 1) * self.heads
        inboxes, more_inboxes = self._inboxes
        return (
            out,
            w_uv,
            lse,
            res,
            self._state_ptr,
            seq_lens,
            query_start_loc,
            *inboxes,
            n_rows,
            n_senders,
            senders,
            readers,
            *strides,
            n_requests,
            self._wait_trips,
            *more_inboxes,
            n_senders + readers * self.heads,
            current_stream_arg(self._device_index),
        )

    def _check_tensors(self, out, w_uv, lse, seq_lens, query_start_loc, res):
        rows, heads = out.shape[0], self.world_size * self.heads
        inputs = [
            ("out", out, (rows, heads, LATENT), torch.bfloat16, 16),
            ("w_uv", w_uv, (heads, LATENT, DIM), torch.bfloat16, 16),
            ("lse", lse, (rows, heads), torch.float32, 4),
        ]
        if seq_lens is not None:
            inputs += self._requests(seq_lens, query_start_loc)
        # The data mover stores whole lines.
        shape = (rows, self.heads * DIM)
        self._check(inputs, ("res", res, shape, torch.bfloat16, LINE))
        check_contiguous(w_uv=w_uv, res=res)
        row, head, value = (s * out.itemsize for s in out.stride())
        if value != 2 or row % 16 or head % 16 or min(row, head) < LATENT * 2:
            raise ValueError("the heads of out must be contiguous and 16 B aligned")
        if max(row, head, *(s * lse.itemsize for s in lse.stride())) >= 1 << 31:
            raise ValueError("the strides of out and lse must fit int32")

    def __call__(
        self,
        out: torch.Tensor,
        w_uv: torch.Tensor,
        lse: torch.Tensor,
        seq_lens: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        res: torch.Tensor | None = None,
        *,
        checked: bool = False,
    ) -> torch.Tensor:
        """Combine ``out @ w_uv`` by *lse* [rows, ranks * heads].

        *out* [rows, ranks * heads, LATENT] bf16, *w_uv* [ranks * heads, LATENT, DIM]
        bf16. *out* and *lse* may have any row and head stride. Without *seq_lens* every
        rank has keys for all rows, a rank without a request for none. Returns *res*
        [rows, heads * DIM], this rank's heads. See ``DcpLseCombine`` for the rest.
        """
        self.check()
        n_rows = out.size(0)
        if res is None:
            res = out.new_empty((n_rows, self.heads * DIM))
        if n_rows == 0:
            return res
        if not checked:
            self._check_tensors(out, w_uv, lse, seq_lens, query_start_loc, res)
        tensors = (out, w_uv, lse, seq_lens, query_start_loc, res)
        ptrs = [0 if t is None else t.data_ptr() for t in tensors]
        n_requests = -1 if seq_lens is None else seq_lens.numel()
        strides = [2 * s for s in out.stride()[:2]] + [4 * s for s in lse.stride()]
        args = self._args(ptrs, n_rows, n_requests, strides)
        launch_preloaded(self._launch(), *args, owner=self._owner)
        return res
