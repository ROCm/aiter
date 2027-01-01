# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host launch of the gfx1250 DCP LSE combine."""

from __future__ import annotations

import functools

import torch
import torch.distributed as dist

from ..comm_collectives_host_shared import (
    DEFAULT_WAIT_TRIPS,
    BoundedWaits,
    _cuda_index,
    launch_preloaded,
    preload_launcher,
)
from ..kernels.comm.two_shot_allreduce import MAX_WORLD, SENTINEL_FILL_BYTE
from ..kernels.dcp_mailbox.combine_gfx1250 import CombineLayout, make_combine_kernel
from ..kernels.tensor_shim import current_stream_arg
from .peer import PeerBuffer, agreed

# Waves of each role at most. More of them only wait for each other at the links.
MAX_SENDERS = 512
MAX_READERS = 768
# What a job sends to all peers together at most, if it has more than one head.
JOB_BYTES = 7 << 10


def _extent(t: torch.Tensor) -> int:
    """Bytes from the first value of *t* to the end of the last."""
    return (sum(s * (n - 1) for s, n in zip(t.stride(), t.shape)) + 1) * t.itemsize


def check_contiguous(**tensors: torch.Tensor) -> None:
    for name, t in tensors.items():
        if not t.is_contiguous():
            raise ValueError(f"{name} must be contiguous")


@functools.cache
def job_heads(n_rows: int, heads: int, head_bytes: int, world_size: int) -> int:
    """Heads of a job. One, as long as every job gets waves of its own."""
    most = JOB_BYTES // ((world_size - 1) * head_bytes)
    n = 1
    while n_rows * heads > MAX_SENDERS and 2 * n <= most and heads % (2 * n) == 0:
        n *= 2
    return n


class DcpLseCombine(BoundedWaits):
    """``dcp_lse_combine`` for up to ``max_rows`` rows of requests, natural-log LSE.

    ``group`` as for ``CombineWorkspace``. The constructor is collective. All ranks
    make the same calls in the same order, each rank on one stream.
    """

    def __init__(
        self,
        group,
        device: torch.device,
        heads: int,
        dim: int,
        max_rows: int,
        *,
        wait_trips: int = DEFAULT_WAIT_TRIPS,
    ):
        owner = type(self).__name__
        self.world_size = group.world_size
        self.heads = heads
        self.dim = dim
        self.max_rows = max_rows
        self._group = group.cpu_group
        self._wait_trips = wait_trips
        self._launches = {}
        self._plans = {}
        with agreed(self._group, f"{owner} setup"):
            if not 0 < wait_trips < 1 << 31:
                raise ValueError(f"wait_trips must fit int32, got {wait_trips}")
            index = _cuda_index(device, owner=owner)
            super().__init__(owner=owner, rank=group.rank_in_group, device_index=index)
            layout = self._layout(1)
            self._state = self._new_state(layout.state_i32, layout.error_at + 2)
        self.peers = PeerBuffer(
            layout.inbox_bytes,
            self._group,
            self.rank,
            self.world_size,
            torch.device("cuda", index),
            fill=SENTINEL_FILL_BYTE,
        )
        inboxes = self.peers.addresses.tolist()
        inboxes += [0] * (MAX_WORLD - self.world_size)
        # What no call changes, in the form that a launch takes
        self._inboxes = inboxes[:4], inboxes[4:]
        self._state_ptr = self._state.data_ptr()

    def _layout(self, n: int) -> CombineLayout:
        return CombineLayout(
            world_size=self.world_size,
            rank=self.rank,
            heads=self.heads,
            dim=self.dim,
            max_rows=self.max_rows,
            job_heads=n,
        )

    @property
    def error_word(self) -> torch.Tensor:
        """The int32 on the GPU that stays above 0 once a wait has run out."""
        at = self._layout(1).error_at
        return self._state[at : at + 1]

    def _job_heads(self, n_rows: int) -> int:
        return job_heads(n_rows, self.heads, self.dim * 2, self.world_size)

    def _launch(self, n: int):
        """The kernel for jobs of *n* heads."""
        if n not in self._launches:
            self._launches[n] = make_combine_kernel(self._layout(n))
        return self._launches[n]

    def _plan(self, n_rows: int) -> tuple:
        """The kernel for *n_rows* rows and its waves: (launcher, senders, readers)."""
        n = self._job_heads(n_rows)
        jobs = n_rows * (self.heads // n)
        return self._launch(n), min(jobs, MAX_SENDERS), min(jobs, MAX_READERS)

    def preload(self) -> None:
        """Compile and load every kernel, so that a graph capture can launch it."""
        with torch.cuda.device(self._device_index):
            self._plans = {m: self._plan(m) for m in range(1, self.max_rows + 1)}
            for launch in dict.fromkeys(launch for launch, *_ in self._plans.values()):
                preload_launcher(launch, *self._args([0] * 5, 1, 1, 1, 1, 0, 0))

    def _args(self, ptrs, n_rows, n_requests, senders, readers, res_row, res_head):
        # Plain numbers: FlyDSL converts them faster than its own types.
        out, lse, seq_lens, query_start_loc, res = ptrs
        inboxes, more_inboxes = self._inboxes
        return (
            out,
            lse,
            self._state_ptr,
            seq_lens,
            query_start_loc,
            res,
            *inboxes,
            n_rows,
            n_requests,
            self._wait_trips,
            senders,
            readers,
            res_row,
            res_head,
            *more_inboxes,
            senders + readers,
            current_stream_arg(self._device_index),
        )

    def _check(self, inputs, result) -> None:
        """Raises unless all fit and *result* lies apart from *inputs*, the first of
        them with a row in dim 0. Each: (name, tensor, shape, dtype, alignment)."""
        for name, t, shape, dtype, align in (*inputs, result):
            if t.shape != shape or t.dtype != dtype or t.is_neg():
                raise ValueError(f"{name} must be {dtype} {shape}")
            if t.device != self._state.device or t.data_ptr() % align:
                raise ValueError(
                    f"{name} must be {align} B aligned on the GPU of the op"
                )
        if self._device_index != torch.cuda.current_device():
            raise ValueError(f"GPU {self._device_index} must be the current device")
        rows = len(inputs[0][1])
        if rows > self.max_rows:
            raise ValueError(f"{rows} rows for an inbox of {self.max_rows}")
        name, res, *_ = result
        first, end = res.data_ptr(), res.data_ptr() + _extent(res)
        for other, t, *_ in inputs:
            if t.data_ptr() < end and first < t.data_ptr() + _extent(t):
                raise ValueError(f"{name} overlaps {other}")

    def _requests(self, seq_lens, query_start_loc) -> list:
        """The inputs of ``_check`` that describe the requests."""
        n = len(seq_lens)
        if n >= 1 << 29:
            raise ValueError(f"{n} requests")
        check_contiguous(seq_lens=seq_lens, query_start_loc=query_start_loc)
        return [
            ("seq_lens", seq_lens, (n,), torch.int32, 4),
            ("query_start_loc", query_start_loc, (n + 1,), torch.int32, 4),
        ]

    def _check_tensors(self, out, lse, seq_lens, query_start_loc, res):
        rows, heads = out.shape[0], self.world_size * self.heads
        if not len(seq_lens):
            raise ValueError("rows without a request")
        inputs = [
            ("out", out, (rows, heads, self.dim), torch.bfloat16, 16),
            ("lse", lse, (rows, heads), torch.float32, 4),
            *self._requests(seq_lens, query_start_loc),
        ]
        shape = (rows, self.heads, self.dim)
        self._check(inputs, ("res", res, shape, torch.bfloat16, 16))
        check_contiguous(out=out, lse=lse)
        row, head, value = (s * res.itemsize for s in res.stride())
        if value != 2 or row % 16 or head % 16 or max(row, head) >= 1 << 31:
            raise ValueError("the heads of res must be contiguous and 16 B aligned")
        # No two heads of res in one place
        end = self.dim * 2
        for step, n in sorted(((row, rows), (head, self.heads))):
            if n > 1 and step < end:
                raise ValueError("the heads of res overlap")
            end += step * (n - 1)

    def __call__(
        self,
        out: torch.Tensor,
        lse: torch.Tensor,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        res: torch.Tensor | None = None,
        *,
        heads_first: bool = False,
        checked: bool = False,
    ) -> torch.Tensor:
        """Combine *out* [rows, ranks * heads, dim] bf16 by *lse* [rows, ranks * heads].

        Rows of a request with ``seq_lens == 0`` have no weight on this rank.
        ``query_start_loc``: the first row of every request, then the number of rows.
        Returns *res* [rows, heads, dim], this rank's heads, of any row and head
        stride, or [heads, rows, dim] with *heads_first*. Raises if an earlier call
        failed. *checked*: the caller has made sure of what ``_check_tensors`` asks for.
        """
        self.check()
        n_rows = out.size(0)
        given = res is not None
        if not given:
            shape = (self.heads, n_rows) if heads_first else (n_rows, self.heads)
            res = out.new_empty((*shape, self.dim))
        if n_rows == 0:
            return res
        if not checked:
            by_row = res.transpose(0, 1) if heads_first else res
            self._check_tensors(out, lse, seq_lens, query_start_loc, by_row)
        # stride() takes longer than to work out the strides of a new result.
        outer, inner = res.stride()[:2] if given else (shape[1] * self.dim, self.dim)
        row, head = (inner, outer) if heads_first else (outer, inner)
        plan = self._plans.get(n_rows)
        if plan is None:
            plan = self._plans[n_rows] = self._plan(n_rows)
        launch, senders, readers = plan
        ptrs = (
            out.data_ptr(),
            lse.data_ptr(),
            seq_lens.data_ptr(),
            query_start_loc.data_ptr(),
            res.data_ptr(),
        )
        n = seq_lens.numel()
        args = self._args(ptrs, n_rows, n, senders, readers, 2 * row, 2 * head)
        launch_preloaded(launch, *args, owner=self._owner)
        return res

    def close(self) -> None:
        """Wait for the last call, then release the peer memory. Collective."""
        super().close()
        if self.peers is None:
            return
        torch.cuda.synchronize(self._device_index)
        dist.barrier(group=self._group)
        self.peers.close_peers()
        dist.barrier(group=self._group)
        self.peers.close()
        self.peers = None
