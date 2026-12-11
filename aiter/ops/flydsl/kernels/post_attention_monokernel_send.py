# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Runtime branches nest here and do not merge.
# ruff: noqa: SIM102

"""The post-attention monokernel's send: one workgroup that posts this rank's quantized
attention output to every peer on the copy engines and returns.

Thread p (p != rank) posts, on peer p's SDMA queue: chunk p's codes and then its scales,
from this rank's source buffer of the call's parity into slice ``rank`` of peer p's receive
buffer of that parity, and then a 4-byte copy of the call number into peer p's flag word for
this rank, which peer p's consumer GEMM waits for (``compile_a6w6_host_4w(k_wait=W)``). The
engine runs a queue in order, so the flag lands after the data, as a MORI signal lands after
its copies (MORI 1.2.5's own signals count into the sender's pool, so they cannot tell the
peer). Nothing waits for the copies: the stream goes on to the GEMM.

Every buffer is in the session's MORI window (``SdmaWindow``). The copy engines read memory,
not the L2s, and the window may be cached: with ``CCO_UNCACHED_WINDOW=0``, and on ROCm 7.2.x,
whose VMM path gives MORI's uncached windows coarse-grained memory. So before the send,
``compile_l2_writeback``'s kernel writes every XCD's L2 back, as the pre-attention monokernel
does before its puts, and the send releases its call number word at system scope before it
posts the copy that reads it.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco

from .communication_ops_utils import _to_ptr_global
from .kernels_common import per_device_cache

THREADS = 64


@per_device_cache
def compile_post_attention_send(
    *, rank, world_size, chunk, chunk_scale, recv, source, parity_bytes, flags, values
):
    """Launcher ``(dev_comm, window, call, stream)`` of rank ``rank`` of ``world_size``.

    Each buffer holds the codes of ``world_size`` chunks of ``chunk`` bytes and then their
    scales, ``chunk_scale`` bytes each. Byte offsets in every rank's window: ``recv`` and
    ``source``, the receive and the source buffer of parity 0, parity 1's ``parity_bytes``
    further on; ``flags``, ``world_size`` Int32 words, one per sender; ``values``, two Int32
    words, one per parity. ``call``: the call number, Int32 (it may wrap); its parity picks
    the buffers and the value word."""
    if not 1 < world_size <= THREADS or not 0 <= rank < world_size:
        raise ValueError(f"rank {rank} of world_size {world_size}")
    codes = world_size * chunk

    @flyc.kernel(
        name=f"post_attention_send_w{world_size}_r{rank}_c{chunk}",
        known_block_size=[THREADS, 1, 1],
    )
    def kernel(dc: fx.Int64, w: fx.Int64, call: fx.Int32):
        tid = fx.Int32(fx.thread_idx.x)
        odd = fx.Int64(call) & 1
        value = values + odd * 4
        # The call number the flags copy, for the engines to read once the data is in.
        if tid == fx.Int32(0):
            window = cco.Window(w)
            fx.generic_store(
                _to_ptr_global(window.lsa_ptr(rank, value), fx.Int32, 4), call
            )
            fx.memory_fence(
                ordering=fx.AtomicOrdering.Release,
                syncscope=fx.rocdl.SyncScope.OneAs,
            )
        fx.barrier()
        if tid < fx.Int32(world_size):
            if tid != fx.Int32(rank):
                peer = tid
                sdma = cco.DevComm(dc).sdma()
                parity = odd * parity_bytes
                sdma.put(
                    peer,
                    w,
                    parity + (recv + rank * chunk),
                    w,
                    parity + fx.Int64(peer) * chunk + source,
                    chunk,
                    0,
                    signal=False,
                )
                sdma.put(
                    peer,
                    w,
                    parity + (recv + codes + rank * chunk_scale),
                    w,
                    parity + fx.Int64(peer) * chunk_scale + (source + codes),
                    chunk_scale,
                    0,
                    signal=False,
                )
                sdma.put(peer, w, flags + rank * 4, w, value, 4, 0, signal=False)

    @flyc.jit
    def launch(dc: fx.Int64, w: fx.Int64, call: fx.Int32, stream: fx.Stream):
        kernel(dc, w, call).launch(grid=(1, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


@per_device_cache
def compile_l2_writeback(*, xcds):
    """Launcher ``(stream)`` of one system-scope release per workgroup, one workgroup per XCD
    (the dispatcher deals a kernel's workgroups to the XCDs round robin). buffer_wbl2 acts on
    the whole L2 of the issuing XCD, whichever kernel dirtied its lines, so this writes back
    what the kernels before it left in the L2s, for the copy engines, which read memory. The
    Attention A2A path flushes its payloads the same way (``make_attention_a2a_flush_kernel``).
    """

    @flyc.kernel(
        name=f"post_attention_l2_writeback_x{xcds}", known_block_size=[THREADS, 1, 1]
    )
    def kernel():
        fx.memory_fence(
            ordering=fx.AtomicOrdering.Release,
            syncscope=fx.rocdl.SyncScope.OneAs,
        )

    @flyc.jit
    def launch(stream: fx.Stream):
        kernel().launch(grid=(xcds, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch
