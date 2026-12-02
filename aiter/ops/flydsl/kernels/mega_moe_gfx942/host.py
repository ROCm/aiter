# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Host side of the MegaMoEGfx942 kernels: one compiled launcher per (builder, device,
compile-time key), launched on the current stream through ``tensor_shim._run_compiled``.

Every launcher takes raw i64 addresses (``fx.Int64``; large_M's take ``fx.Pointer``s),
i32 scalars and the stream, so its compiled form depends on the device and the
compile-time key only."""

import functools

import flydsl.expr as fx
import torch

from ..tensor_shim import _run_compiled, current_stream_arg, ptr_arg


@functools.cache
def launcher(builder, device, **key):
    """``builder(**key)``, one per device: a compiled launcher runs on one device."""
    return builder(**key)


def launch(fn, *args, pointers=False):
    """Launch ``fn`` on the current stream; a tensor goes in as its address (``pointers``:
    as an ``fx.Pointer``), None as 0."""

    def arg(a):
        if isinstance(a, torch.Tensor):
            return ptr_arg(a, fx.Int32) if pointers else a.data_ptr()
        return 0 if a is None else a

    _run_compiled(fn, *map(arg, args), current_stream_arg())


def symmetric(shape, dtype):
    """A zeroed tensor in the MORI symmetric heap (collective: every rank allocates the
    same tensors in the same order)."""
    from mori.shmem import mori_shmem_create_tensor

    t = mori_shmem_create_tensor(shape, dtype)
    t.zero_()
    return t


def peer_table(t, rank, world_size):
    """int64 [world_size]: every rank's address of the symmetric tensor ``t``."""
    import mori.shmem as ms

    return torch.tensor(
        [ms.shmem_ptr_p2p(t.data_ptr(), rank, p) for p in range(world_size)],
        dtype=torch.int64,
        device=t.device,
    )


class RowBuffers:
    """The big buffers of an instance's extend paths, which its main path and large_M
    share: in the MORI heap, the receive rows of the routes sent to this rank (fp8 x
    [rows, H], its f32 scales per 128 columns [rows, H / 128], destination ids [rows],
    route weights [rows]) and the bf16 output rows of this rank's tokens [tokens, H]
    peers add into them); in device memory, the fp8 x of this rank's tokens [tokens, H]
    and its f32 scales per 128 columns [tokens, H / 128], GEMM1's fp8 output [rows, I] and
    its rows * I / 128 f32 scales (the main path stores them by row, large_M by
    128-column group).

    Sharing is safe because the two paths never overlap: a call runs one of them, every
    rank makes the same calls, and every call starts with a count exchange that all
    ranks must enter (no peer writes into this rank's buffers before this rank's call
    began) and ends with a finish barrier after every rank's mega kernel (no peer
    reads or adds into them after the call). Each path keeps its own workspace and
    epoch. Construction is collective: every rank allocates the same tensors in the
    same order."""

    def __init__(self, rows, tokens, model_dim, inter_dim):
        rows, tokens = int(rows), int(tokens)
        H, I = int(model_dim), int(inter_dim)
        self.rows, self.tokens, self.groups = rows, tokens, I // 128
        self.recv_a = symmetric((rows, H), torch.uint8)
        self.recv_scale = symmetric((rows, H // 128), torch.float32)
        self.down_ids = symmetric((rows,), torch.int32)
        self.recv_w = symmetric((rows,), torch.float32)
        self.out = symmetric((tokens, H), torch.bfloat16)
        dev = self.out.device
        self.x8 = torch.empty((tokens, H), dtype=torch.uint8, device=dev)
        self.xs = torch.empty((tokens, H // 128), dtype=torch.float32, device=dev)
        self.a2 = torch.empty((rows, I), dtype=torch.uint8, device=dev)
        self.a2_scale = torch.empty(rows * self.groups, dtype=torch.float32, device=dev)

    def take(self, rows, tokens):
        """Views of the first ``rows`` receive rows and ``tokens`` output rows: what a
        path of that capacity would allocate (``a2_scale`` [rows, I / 128] by row,
        ``a2_scale_t`` [I / 128, rows] by group, the same values)."""
        if rows > self.rows or tokens > self.tokens:
            raise ValueError(
                f"{rows} receive rows / {tokens} tokens: the shared buffers hold "
                f"{self.rows} / {self.tokens}"
            )
        scales = self.a2_scale[: rows * self.groups]
        return {
            "recv_a": self.recv_a[:rows],
            "recv_scale": self.recv_scale[:rows],
            "down_ids": self.down_ids[:rows],
            "recv_w": self.recv_w[:rows],
            "out": self.out[:tokens],
            "x8": self.x8[:tokens],
            "xs": self.xs[:tokens],
            "a2": self.a2[:rows],
            "a2_scale": scales.view(rows, self.groups),
            "a2_scale_t": scales.view(self.groups, rows),
        }
