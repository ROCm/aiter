# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Runtime branches nest here and do not merge.
# ruff: noqa: SIM102

"""The post-attention monokernel's send: one workgroup that puts this rank's quantized
attention output to every peer on the copy engines, then raises the peer's flag for it.

Thread p (p != rank) takes peer p, on the peer's SDMA queue: chunk p's codes and then its
scales, from this rank's source buffer into slice ``rank`` of peer p's receive buffer of the
call's parity; a drain of the queue; a release store of the call number into peer p's flag
word for this rank, which peer p's consumer GEMM waits for
(``compile_a6w6_host_4w(k_wait=W)``). The puts' own signals are not used: MORI 1.2.5's
signalled put counts into the sender's pool, not the peer's.

Every buffer is in the session's MORI window (``SdmaWindow``), which is uncached: the
quantize's stores to the source bypass L2, so the engines read what it wrote without an L2
writeback.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco

from .communication_ops_utils import _to_ptr_global
from .kernels_common import per_device_cache

THREADS = 64


@per_device_cache
def compile_post_attention_send(
    *, rank, world_size, chunk, chunk_scale, recv, parity_bytes, source, flags
):
    """Launcher ``(dev_comm, window, call, stream)`` of rank ``rank`` of ``world_size``.

    Byte offsets in every rank's window: ``recv``, the receive buffer of parity 0, and
    ``source``, each the codes of ``world_size`` chunks of ``chunk`` bytes and then their
    scales, ``chunk_scale`` bytes each; the receive buffer of parity 1 is ``parity_bytes``
    further on. ``flags``: ``world_size`` Int32 words, one per sender. ``call``: the call
    number, Int32 (it may wrap); its parity picks the receive buffer."""
    if not 1 < world_size <= THREADS or not 0 <= rank < world_size:
        raise ValueError(f"rank {rank} of world_size {world_size}")
    codes = world_size * chunk

    @flyc.kernel(
        name=f"post_attention_send_w{world_size}_r{rank}_c{chunk}",
        known_block_size=[THREADS, 1, 1],
    )
    def kernel(dc: fx.Int64, w: fx.Int64, call: fx.Int32):
        tid = fx.Int32(fx.thread_idx.x)
        if tid < fx.Int32(world_size):
            if tid != fx.Int32(rank):
                peer = tid
                sdma = cco.DevComm(dc).sdma()
                window = cco.Window(w)
                parity = (fx.Int64(call) & 1) * parity_bytes
                sdma.put(
                    peer,
                    w,
                    parity + (recv + rank * chunk),
                    w,
                    fx.Int64(peer) * chunk + source,
                    chunk,
                    0,
                    signal=False,
                )
                sdma.put(
                    peer,
                    w,
                    parity + (recv + codes + rank * chunk_scale),
                    w,
                    fx.Int64(peer) * chunk_scale + (source + codes),
                    chunk_scale,
                    0,
                    signal=False,
                )
                sdma.quiet_queue(peer, 0)
                fx.memory_fence(
                    ordering=fx.AtomicOrdering.Release,
                    syncscope=fx.rocdl.SyncScope.OneAs,
                )
                fx.generic_store(
                    _to_ptr_global(window.lsa_ptr(peer, flags + rank * 4), fx.Int32, 4),
                    call,
                    memory_order=fx.AtomicOrdering.Release,
                    syncscope=fx.rocdl.SyncScope.OneAs,
                )

    @flyc.jit
    def launch(dc: fx.Int64, w: fx.Int64, call: fx.Int32, stream: fx.Stream):
        kernel(dc, w, call).launch(grid=(1, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch
