# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host launch for the gfx1250 pack of the queries and the all-gathers of queries and
scores in front of the sparse MLA decode with decode context parallelism."""

from __future__ import annotations

import torch
from flydsl.expr.typing import Int32, Int64

from .comm_collectives_host_shared import (
    DEFAULT_WAIT_TRIPS,
    BoundedWaits,
    _cuda_index,
    check_launch_outside_capture,
    preload_launcher,
)
from .kernels.comm.query_score_gather_keys import (
    QueryScoreLayout,
    can_join,
    make_query_score_gather_kernel,
)
from .kernels.comm.row_exchange import row_host_error_at, row_state_i32
from .kernels.comm.two_shot_allreduce import MAX_WORLD
from .kernels.mla_gfx1250.dcp_top_scores import BEST
from .kernels.mla_gfx1250.k3_mla_640_q_pack import NOPE, RECORD, ROPE
from .kernels.mla_gfx1250.sparse_mla_decode import NUM_HEADS
from .kernels.tensor_shim import _run_compiled, current_stream_arg

# Addresses, strides and page of a call without new keys
_NO_KEY = (0, 0, 0, 0, 0, 0, 1, 0)


class QueryScoreGather(BoundedWaits):
    """Launch wrapper for ``query_score_gather``, for up to ``max_rows`` rows.

    ``inbox_ptrs``: the inbox of every rank, by rank, mapped into this process,
    ``query_score_inbox_bytes`` each. Every byte must be ``SENTINEL_FILL_BYTE`` on every
    rank before any rank makes its first call. All ranks make the same calls in the same
    order, each rank on one stream.
    """

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        inbox_ptrs: list[int],
        max_rows: int,
        device: torch.device,
        wait_trips: int = DEFAULT_WAIT_TRIPS,
    ):
        if len(inbox_ptrs) != world_size:
            raise ValueError(f"{len(inbox_ptrs)} inboxes for {world_size} ranks")
        if not 0 < wait_trips < 1 << 31:
            raise ValueError(f"wait_trips must fit int32, got {wait_trips}")
        owner = type(self).__name__
        index = _cuda_index(device, owner=owner)
        super().__init__(owner=owner, rank=rank, device_index=index)
        self.world_size = world_size
        self.max_rows = max_rows
        self._wait_trips = wait_trips
        self._inboxes = list(inbox_ptrs) + [0] * (MAX_WORLD - world_size)
        self._state = self._new_state(
            row_state_i32(max_rows), row_host_error_at(max_rows)
        )
        self._units = torch.cuda.get_device_properties(index).multi_processor_count
        self._ways = (1, 2, 3) if can_join(world_size) else (1, 2)
        self._launches = {}

    def _halves(self, n_rows: int) -> int:
        """Blocks that send a row, 3: 2, and the same blocks read. Two and one that reads
        where each gets a compute unit. With more rows they share units, then two that do
        both are faster up to three rows for four units (measured with 4 ranks)."""
        if 3 * n_rows <= self._units:
            return 2
        if 3 not in self._ways:
            return 1
        return 3 if 4 * n_rows < 3 * self._units else 2

    def _launch(self, halves: int):
        """(kernel, its layout)."""
        if halves not in self._launches:
            layout = QueryScoreLayout(
                world_size=self.world_size,
                rank=self.rank,
                max_rows=self.max_rows,
                halves=min(halves, 2),
                joined=halves == 3,
            )
            self._launches[halves] = make_query_score_gather_kernel(layout), layout
        return self._launches[halves]

    def preload(self) -> None:
        """Compile and load every kernel, so that a graph capture can launch it."""
        with torch.cuda.device(self._device_index):
            for halves in self._ways:
                launch, _ = self._launch(halves)
                preload_launcher(launch, *self._args([0] * 5, 0, 0, 0))

    def _args(self, ptrs, n_rows, rope_stride, blocks, key=_NO_KEY):
        nope, rope, scores, query_out, score_out = ptrs
        inboxes = [Int64(p) for p in self._inboxes]
        return (
            Int64(nope),
            Int64(rope),
            Int64(scores),
            Int64(self._state.data_ptr()),
            *inboxes[:4],
            Int32(n_rows),
            Int32(self._wait_trips),
            Int32(rope_stride),
            *inboxes[4:],
            Int64(query_out),
            Int64(score_out),
            *(Int64(p) for p in key[:4]),
            *(Int32(n) for n in key[4:]),
            Int32(blocks),
            current_stream_arg(self._device_index),
        )

    def takes(
        self, q_nope: torch.Tensor, q_pe: torch.Tensor, scores: torch.Tensor
    ) -> bool:
        """Whether a call can have these inputs. By shapes only, so all ranks agree."""
        rows, heads = q_nope.shape[0], NUM_HEADS // self.world_size
        return (
            q_nope.dtype == q_pe.dtype == torch.bfloat16
            and scores.dtype == torch.float32
            and 0 < rows <= self.max_rows
            and q_nope.shape == (rows, heads, NOPE)
            and q_pe.shape == (rows, heads, ROPE)
            and scores.shape == (rows, BEST)
            and q_nope.is_contiguous()
            and scores.is_contiguous()
        )

    @staticmethod
    def takes_key(
        kv_c: torch.Tensor, k_pe: torch.Tensor, cache: torch.Tensor, slots: torch.Tensor
    ) -> bool:
        """Whether a call can insert these keys. A rank can decide that alone."""
        rows = slots.numel()
        return (
            kv_c.dtype == k_pe.dtype == torch.bfloat16
            and kv_c.device == k_pe.device == slots.device == cache.device
            and rows > 0
            and slots.dtype == torch.int64
            and slots.dim() == 1
            and slots.is_contiguous()
            and kv_c.shape == (rows, NOPE)
            and k_pe.shape == (rows, ROPE)
            and kv_c.stride(1) == k_pe.stride(1) == 1
            and (kv_c.data_ptr() | k_pe.data_ptr()) % 4 == 0
            and (kv_c.stride(0) | k_pe.stride(0)) % 2 == 0
            and cache.element_size() == 1
            and cache.dim() == 3
            and cache.shape[2] == RECORD
            and cache.stride(2) == 1
            and cache.stride(1) == RECORD
            and 0 < cache.shape[1]
            and cache.stride(0) % RECORD == 0
            and cache.shape[1] * RECORD <= cache.stride(0) < 1 << 31
            and 0 < cache.shape[0]
            and 0 <= 2 * kv_c.stride(0) < 1 << 31
            and 0 <= 2 * k_pe.stride(0) < 1 << 31
            and cache.shape[0] * cache.shape[1] < 1 << 31
            and cache.data_ptr() % 16 == 0
        )

    def _key(self, kv_c, k_pe, cache, slots):
        tensors = (kv_c, k_pe, slots, cache)
        strides = 2 * kv_c.stride(0), 2 * k_pe.stride(0)
        ptrs = [t.data_ptr() for t in tensors]
        return (*ptrs, *strides, cache.shape[1], cache.stride(0))

    def __call__(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        scores: torch.Tensor,
        key: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The records of ``k3_mla_640_q_pack(q_nope, q_pe)`` of all ranks, uint8 [rows,
        96, 640], and *scores* of all ranks, fp32 [rows, ranks * 2048]. *q_nope*: bf16
        [rows, 96 / ranks, 512], *q_pe*: [rows, 96 / ranks, 64]. The bits of a NaN can be
        others, the same on every rank. *key*, the arguments of
        ``k3_mla_640_concat_and_cache``: a key a row that goes into the cache of this
        rank besides. Raises if an earlier call failed."""
        self.check()
        if not self.takes(q_nope, q_pe, scores):
            raise ValueError(
                f"no kernel for {tuple(q_nope.shape)} {q_nope.dtype}, "
                f"{tuple(q_pe.shape)} {q_pe.dtype} and {tuple(scores.shape)} "
                f"{scores.dtype}"
            )
        n_rows, heads, _ = q_nope.shape
        rope = q_pe.reshape(n_rows * heads, ROPE)
        if (
            rope.stride(1) != 1
            or rope.data_ptr() % 4
            or rope.stride(0) % 2
            or 6 * rope.stride(0) + 2 * ROPE >= 1 << 31
        ):
            # The kernel loads 4 bytes at a time.
            rope = rope.clone(memory_format=torch.contiguous_format)
        records = q_nope.new_empty((n_rows, NUM_HEADS, RECORD), dtype=torch.uint8)
        all_scores = scores.new_empty((n_rows, self.world_size * BEST))
        if key is None:
            key = _NO_KEY
        elif self.takes_key(*key) and len(key[-1]) == n_rows:
            key = self._key(*key)
        else:
            raise ValueError("no kernel for these keys")
        launch, layout = self._launch(self._halves(n_rows))
        check_launch_outside_capture(launch, owner=self._owner)
        tensors = (q_nope, rope, scores, records, all_scores)
        ptrs = [t.data_ptr() for t in tensors]
        blocks = layout.blocks(n_rows)
        args = self._args(ptrs, n_rows, 2 * rope.stride(0), blocks, key)
        _run_compiled(launch, *args)
        return records, all_scores
